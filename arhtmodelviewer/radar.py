"""Simulated WSR-88D radars that scan the ArWen patches.

* Reflectivity is ArWen's own WRF ``refl10cm_hm`` (the Morrison scheme's
  10-cm reflectivity, with melting graupel/hail), interpolated in linear Z.
* ZDR, rho_hv, KDP and fall speed come from the scheme's mass and number
  (polarimetry.py): gamma rain, exponential snow and rimed ice, oblate
  spheroids canted at random, the dielectric of water, ice, air and their
  melting mixtures.  The rain's drop sizes are sorted by the storm-relative
  wind on the way down (ZDR arcs), lofted rain freezes small drops first
  (ZDR columns), melting snow makes the bright band, and rimed ice grows
  into stones as big as the scheme's reflectivity asks (hail cores).
* Along each radial: wavelength-dependent attenuation, two-way, of H and of
  H - V (ZDR), with shadows behind heavy cores (strongest for a DOW's X
  band); the antenna's sidelobes in azimuth and elevation, its own pattern
  per radar; and three-body scatter spikes downrange of hail cores.
* Beams follow the 4/3-earth model along great circles from the real site,
  are filled over the beam's depth (5 sub-beams) and width (the neighbouring
  radials), weighted by the two-way antenna pattern, and
  carry the model wind along the local beam direction minus the
  reflectivity-weighted fall speed.  Spectrum width comes from the
  sub-grid TKE plus the velocity spread inside the beam.
* Sweeps follow the real VCP layouts and are sampled when the model reaches
  each sweep's scan time; a finished volume becomes NEXRAD Level II.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace

import numpy as np

from . import geo
from .polarimetry import LAMBDA_S

KE_RE = 4.0 / 3.0 * 6371000.0
BEAMWIDTH = 0.95                     # deg (WSR-88D)
SUB_OFFSETS = (-0.5, -0.25, 0.0, 0.25, 0.5)
# A target off the beam's axis echoes by the antenna's two-way power pattern, exp(-8 ln2 (angle /
# beamwidth)^2): 0.71 at a quarter beamwidth, 0.25 at half (the one-way pattern's 0.84 and 0.50
# made the beam about 1.4x too wide).  Across azimuth the antenna turns while it dwells, which
# widens the beam there (Torres & Curtis 2007): 1.02 deg for 0.5-degree super-resolution radials,
# 1.39 for 1-degree ones.
TWO_WAY = 8.0 * math.log(2.0)
EFFECTIVE_BEAMWIDTH = {True: 1.02, False: 1.39}      # deg across azimuth, by super-resolution
SL_MAX = 10                       # vertical sidelobe samples per gate (antenna_sidelobes)
SIDELOBE_MIN_DBZ = 40.0           # echo weaker than this cannot show through a sidelobe 50+ dB down

# Level II gate layout
REF_FIRST, REF_GATE, REF_NGATES = 2125.0, 250.0, 1832       # to ~460 km
DOP_FIRST, DOP_GATE, DOP_NGATES = 2125.0, 250.0, 1192       # to ~300 km

# (name, scale, offset, word bits) -- code = value * scale + offset
MOMENTS = {
    "REF": (2.0, 66.0, 8),
    "VEL": (2.0, 129.0, 8),
    "SW": (2.0, 129.0, 8),
    "ZDR": (16.0, 128.0, 8),
    "PHI": (2.8361, 2.0, 16),
    "RHO": (300.0, -60.5, 8),
}
# Nyquist written to Level II with dealiased velocities: past anything a sweep can hold (+-63.5 m/s
# in 0.5 m/s steps), so a viewer's own dealiasing (GR2Analyst's) finds nothing to unfold
DEALIASED_NYQUIST = 127.0
VEL_DEALIASED_SCALE = 1.0     # codes per m/s of dealiased velocity: 1 m/s steps reach +-127 m/s


# ------------------------------------------------------------------ VCPs
@dataclass
class Cut:
    elev: float
    kind: str          # "surv" (REF + dual-pol), "dop" (VEL/SW + REF), "both"
    seconds: float     # scan time
    nyquist: float     # m/s: the PRF's true Nyquist velocity (lambda PRF / 4)
    super_res: bool
    # gate layout (WSR-88D unless given): first gate and spacing (m), gates of REF and of the Doppler
    # moments, and how far the cut is sampled to find the echoes that fold into it (range_fold)
    first: float = REF_FIRST
    gate: float = REF_GATE
    n_ref: int = 0
    n_dop: int = DOP_NGATES
    n_far: int = REF_NGATES
    radials: int = 0   # 0: 720 with super-resolution, else 360
    wavelength: float = 0.1071   # m (S band; C band 0.0532)
    unamb: float = 0.0           # m: the unambiguous range when not the PRF's own (dual-PRF C-band radars)

    def __post_init__(self):
        if not self.n_ref:
            self.n_ref = REF_NGATES if self.kind in ("surv", "both") else DOP_NGATES

    @property
    def nrad(self) -> int:
        return self.radials or (720 if self.super_res else 360)

    @property
    def unamb_m(self) -> float:
        """Unambiguous range of the cut's PRF (m): c / (2 PRF) = c lambda / (8 Va)."""
        if self.kind == "surv":
            return self.first + self.gate * self.n_ref
        if self.unamb > 0.0:
            return self.unamb
        return 2.99792458e8 * self.wavelength / (8.0 * self.nyquist)


def _vcp_cuts(number: int, sails: int = 0) -> list[Cut]:
    def split(e, s1, s2, sr=True):
        return [Cut(e, "surv", s1, 8.9, sr), Cut(e, "dop", s2, 28.5, sr)]

    if number in (212, 12):
        cuts = (split(0.5, 21.5, 20.0) + split(0.9, 21.5, 20.0) + split(1.3, 21.5, 20.0)
                + [Cut(1.8, "both", 13.5, 26.4, True), Cut(2.4, "both", 13.5, 26.4, True),
                   Cut(3.1, "both", 13.5, 26.4, True), Cut(4.0, "both", 13.0, 26.4, True)]
                + [Cut(e, "both", 11.5, 33.0, False) for e in (5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5)])
    elif number == 215:
        cuts = (split(0.5, 23.0, 21.0) + split(0.9, 23.0, 21.0) + split(1.3, 23.0, 21.0)
                + [Cut(e, "both", 14.0, 26.4, True) for e in (1.8, 2.4, 3.1, 4.0)]
                + [Cut(e, "both", 12.0, 30.0, False) for e in (5.1, 6.4, 8.0, 10.0, 12.0, 14.0, 16.7, 19.5)])
    elif number == 35:
        cuts = (split(0.5, 33.0, 30.0) + split(0.9, 33.0, 30.0) + split(1.3, 33.0, 30.0)
                + [Cut(e, "both", 30.0, 26.4, True) for e in (1.8, 2.4, 3.1, 4.0, 5.1, 6.4)])
    else:
        raise ValueError(f"VCP {number} is not supported (212, 12, 215, 35)")
    if sails:
        # SAILS / MESO-SAILS: extra 0.5 deg split cuts spread through the volume
        base = cuts
        n = len(base)
        out = []
        insert_at = [int(round(n * (k + 1) / (sails + 1))) for k in range(sails)]
        for i, c in enumerate(base):
            out.append(c)
            if i + 1 in insert_at:
                out.extend(split(0.5, 21.5, 20.0))
        cuts = out
    return cuts


# TDWR (Terminal Doppler Weather Radar): C band (5.32 cm), a 0.55-degree beam, 150 m gates and 1-degree
# radials.  Its "hazardous weather" mode: a long-range, low-PRF reflectivity scan at the base tilt (to 460 km,
# 300 m gates, no Doppler), then Doppler tilts to 89.7 km at a high PRF -- a Nyquist of only ~18-23 m/s, so
# its velocities fold, and an unambiguous range of only ~90-110 km, so storms beyond it fold back in as
# range-folded (purple) gates -- with the base Doppler tilt repeated every few tilts (once a minute in real
# scanning).  No dual polarization.
TDWR_VCP = 90
TDWR_LAMBDA = 0.0532


def _tdwr_cuts() -> list[Cut]:
    def dop(e, nyq):
        return Cut(e, "dop", 10.0, nyq, False, first=150.0, gate=150.0, n_ref=598, n_dop=598, n_far=3066,
                   radials=360, wavelength=TDWR_LAMBDA)
    lr = Cut(0.3, "surv", 12.0, 8.0, False, first=300.0, gate=300.0, n_ref=1533, n_dop=0, n_far=1533,
             radials=360, wavelength=TDWR_LAMBDA)
    base = [dop(0.3, 19.6)]
    cuts = [lr] + base
    for k, (e, nyq) in enumerate(((0.6, 21.3), (1.0, 18.5), (1.6, 19.6), (2.4, 21.3), (3.3, 18.5), (4.4, 19.6),
                                  (5.9, 21.3), (7.8, 18.5), (10.3, 19.6), (13.6, 21.3), (18.0, 18.5))):
        cuts.append(dop(e, nyq))
        if k in (2, 6):                                   # the base tilt again, about once a minute
            cuts.append(dop(0.3, 19.6))
    return cuts


# DOW (Doppler on Wheels, the DOW6 / DOW7 of the University of Illinois' facility): X band (9.35-9.5 GHz, 3.2 cm),
# a 2.4 m dish's 0.93-degree beam, dual polarization, two 250 kW transmitters.  Its tornado mode: full 360-degree
# PPIs at 50 deg/s (7.2 s a sweep) with 0.5-degree radials and 75 m gates (VORTEX2's setting) to 60 km, 0.5 to 16
# degrees in about 1.5 minutes.  Dual-PRF processing keeps the low PRF's ~75 km unambiguous range and unfolds the
# velocities to an extended Nyquist.  X band attenuates: heavy cores leave weak or empty wedges behind them.
DOW_VCP = 81
DOW_LAMBDA = 0.0318
DOW_IDS = ("DOW6", "DOW7", "DOW8")
DOW_TILTS = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
DOW_GATES = (25.0, 50.0, 75.0)     # m: the gate lengths offered (the DOWs run 15-600 m)
DOW_RANGE = 60000.0                 # m sampled


def _dow_cuts(gate: float = 75.0) -> list[Cut]:
    gate = min(DOW_GATES, key=lambda g: abs(g - float(gate or 75.0)))
    n = int(round(DOW_RANGE / gate))
    return [Cut(e, "both", 7.2, 40.0, True, first=gate, gate=gate, n_ref=n, n_dop=n, n_far=n,
                radials=720, wavelength=DOW_LAMBDA, unamb=75000.0) for e in DOW_TILTS]


# The legacy WSR-88D (the 1990s to 2008, before super-resolution (Build 10, 2008) and dual polarization (2011-13)):
# 1-degree radials everywhere, reflectivity in 1 km gates to 460 km and velocity / spectrum width in 250 m gates to
# 230 km, no dual pol, and the old precipitation VCPs -- 11 (14 tilts in 5 min, for severe storms) and 21 (9 tilts in
# 6 min) -- whose two lowest tilts are split (a low-PRF surveillance sweep for reflectivity, then a high-PRF Doppler
# sweep for velocity).  Level II of the time: message type 1 radials (level2.encode_volume_legacy).
LEGACY_VCPS = (11, 21)
LEGACY_REF_GATES = 4             # 250 m samples averaged into each 1 km reflectivity gate
LEGACY_N_DOP = 920               # 250 m Doppler gates: to ~230 km
# as the legacy RDAs laid their gates out (checked on KTLX 1999-05-03 and 2005-05-12 archives): reflectivity's first
# gate centred at 0 m (460 x 1 km), the Doppler moments' at -375 m (920 x 250 m) -- the gates nearer than the
# model's first (REF_FIRST, 2125 m) are written empty
LEGACY_REF_FIRST, LEGACY_REF_N = 0.0, 460
LEGACY_DOP_FIRST = -375.0


def _legacy_cuts(number: int) -> list[Cut]:
    def c(e, kind, s, nyq):
        return Cut(e, kind, s, nyq, False, n_dop=LEGACY_N_DOP, radials=360)

    if number == 21:
        cuts = ([c(0.5, "surv", 34.0, 8.9), c(0.5, "dop", 30.0, 22.9), c(1.45, "surv", 34.0, 8.9),
                 c(1.45, "dop", 30.0, 22.9)]
                + [c(e, "both", 33.0, 22.9) for e in (2.4, 3.35, 4.3, 6.0)]
                + [c(e, "both", 36.0, 32.9) for e in (9.9, 14.6, 19.5)])
    else:
        cuts = ([c(0.5, "surv", 17.0, 8.9), c(0.5, "dop", 18.0, 27.1), c(1.45, "surv", 17.0, 8.9),
                 c(1.45, "dop", 18.0, 27.1)]
                + [c(e, "both", 20.0, 26.4) for e in (2.4, 3.35, 4.3, 5.25, 6.2)]
                + [c(e, "both", 18.6, 34.3) for e in (7.5, 8.7, 10.0, 12.0, 14.0, 16.7, 19.5)])
    return cuts


def legacy_ref(dbz, has):
    """Reflectivity in 1 km gates the way a legacy RDA made it -- the mean (linear Z) of the 4 x 250 m samples in
    each that hold echo (at least 2 of them) -- on its gates (LEGACY_REF_FIRST, LEGACY_REF_N): (dbz, has)."""
    import cupy as cp
    n, ng = dbz.shape
    k = LEGACY_REF_GATES
    g = 1000.0 * k / 4.0
    # the first whole 1 km gate whose samples (REF_FIRST + 250 i) all lie inside it, and the samples it starts at
    k0 = int(math.ceil((REF_FIRST - REF_GATE / 2 + g / 2 - LEGACY_REF_FIRST) / g))
    s0 = int(round((LEGACY_REF_FIRST + k0 * g - g / 2 + REF_GATE / 2 - REF_FIRST) / REF_GATE))
    m = min((ng - s0) // k, LEGACY_REF_N - k0)
    h = has[:, s0:s0 + m * k].reshape(n, m, k)
    z = cp.where(h, 10.0 ** (0.1 * dbz[:, s0:s0 + m * k].reshape(n, m, k)), 0.0).sum(axis=2)
    cnt = h.sum(axis=2)
    out = cp.full((n, k0 + m), -99.0, cp.float32)
    ok = cp.zeros((n, k0 + m), bool)
    out[:, k0:] = 10.0 * cp.log10(cp.maximum(z / cp.maximum(cnt, 1), 1e-10))
    ok[:, k0:] = cnt >= 2
    return out, ok


VCP_INFO = {
    11: "VCP 11 (1990s) - severe weather, 14 tilts in 5 min",
    21: "VCP 21 (1990s) - precipitation, 9 tilts in 6 min",
    212: "VCP 212 - precipitation, 14 tilts (SAILS-capable)",
    12: "VCP 12 - precipitation, 14 tilts",
    215: "VCP 215 - general precipitation, 15 tilts",
    35: "VCP 35 - clear air / light precipitation",
    TDWR_VCP: "TDWR hazardous mode - C band, 15 scans, base tilt every few tilts",
    DOW_VCP: "DOW tornado mode - X band, 12 tilts 0.5-16 deg, 75 m gates, ~1.5 min",
}


@dataclass
class Radar:
    icao: str
    lat: float
    lon: float
    elev_m: float = 300.0          # site elevation (m MSL), recorded in Level II
    vcp: int = 212
    sails: int = 1
    alias: bool = False            # fold velocities at the cut's Nyquist (raw, as a real RDA sends them)
    volume_s: float = 150.0        # s per volume, every sweep sped up alike; 0 = the VCP's own timing
    floor_dbz: float = -5.0        # gates below this are 'below threshold'
    noise: bool = True             # scatter each gate's moments like a real radar's estimates (add_noise)
    clear_air: float = 1.0         # insects / Bragg echo in the boundary layer and noise speckle (clear_air_z); 0 = none
    dwell_factor: float = 1.0      # VCP scan time / this radar's (faster volumes: fewer pulses per gate)
    tower_m: float = 20.0
    kind: str = "wsr88d"           # "wsr88d" (S band, dual pol), "tdwr" (C band, single pol), "cband"
                                   # (an international C-band radar: dual pol, 1-degree beam, dual-PRF velocity)
                                   # or "dow" (a Doppler on Wheels: X band, 0.93 deg, 75 m gates, parked anywhere)
    gate_m: float = 75.0           # a DOW's gate length (m)
    beamwidth: float = BEAMWIDTH   # deg
    sens_50km: float = -5.0        # dBZ at 50 km with SNR 0 dB
    x: float = 0.0                 # world metres (filled by the engine)
    y: float = 0.0
    export: bool = True
    # schedule
    vol_start: float | None = None
    next_cut: int = 0
    cuts: list = field(default_factory=list)
    vol_sweeps: list = field(default_factory=list)
    latest: dict = field(default_factory=dict)   # last sweep per (elev, moment) for display
    volumes_written: int = 0
    cut_offsets: tuple[float, ...] = field(init=False, repr=False)
    _volume_seconds: float = field(init=False, repr=False)

    def __post_init__(self):
        if self.kind == "tdwr":
            self.vcp, self.sails, self.beamwidth = TDWR_VCP, 0, 0.55
            self.sens_50km = -2.0                         # a smaller antenna, shorter pulses
            cuts = _tdwr_cuts()
        elif self.kind == "dow":
            # its own scan, not sped up to the run's radar volume time; a ~4 m mast on the truck
            self.vcp, self.sails, self.beamwidth, self.tower_m = DOW_VCP, 0, 0.93, 4.0
            self.sens_50km = 5.0                          # -5 dBZ at 15 km
            self.volume_s = 0.0
            cuts = _dow_cuts(self.gate_m)
        elif self.kind == "legacy":
            self.vcp = self.vcp if self.vcp in LEGACY_VCPS else 11
            self.sails = 0
            cuts = _legacy_cuts(self.vcp)
        else:
            cuts = _vcp_cuts(self.vcp, self.sails if self.vcp in (212, 215) else 0)
            if self.kind == "cband":
                # Europe's, Canada's, Japan's ... C-band radars scan much as a WSR-88D does here, but their
                # shorter wavelength attenuates through heavy cores; dual-PRF processing unfolds their
                # velocities to an extended Nyquist and keeps the long unambiguous range of the low PRF
                self.beamwidth, self.sens_50km = 1.0, -3.0
                cuts = [replace(c, wavelength=TDWR_LAMBDA, unamb=c.unamb_m) for c in cuts]
        if self.volume_s > 0:
            # faster than a WSR-88D can turn (like a phased-array radar), for frequent volumes:
            # the VCP's tilts and order, each sweep shortened by the same factor
            f = self.volume_s / sum(c.seconds for c in cuts)
            cuts = [replace(c, seconds=c.seconds * f) for c in cuts]
            self.dwell_factor = 1.0 / f
        self.cuts = cuts
        offsets, elapsed = [], 0.0
        for cut in cuts:
            offsets.append(elapsed)
            elapsed += cut.seconds
        self.cut_offsets = tuple(offsets)
        self._volume_seconds = sum(c.seconds for c in cuts)

    @property
    def dualpol(self) -> bool:
        return self.kind not in ("tdwr", "legacy")

    @property
    def volume_seconds(self) -> float:
        return self._volume_seconds

    def nyquist(self, cut: Cut) -> float:
        """The Nyquist velocity recorded in Level II for this cut."""
        return cut.nyquist if self.alias else DEALIASED_NYQUIST

    def to_json(self) -> dict:
        return {"icao": self.icao, "kind": self.kind, "lat": self.lat, "lon": self.lon, "elev": self.elev_m,
                "vcp": self.vcp, "sails": self.sails, "dealias": not self.alias,
                "volume_min": round(self.volume_s / 60.0, 2),
                "floor": self.floor_dbz, "noise": self.noise, "clear_air": self.clear_air,
                "x": self.x, "y": self.y, "export": self.export, "gate": self.cuts[0].gate if self.cuts else None,
                "volumes": self.volumes_written,
                "volume_seconds": round(self.volume_seconds, 1)}


# --------------------------------------------------------------- kernels
_SRC = r"""
#define PI_F 3.14159265f
__device__ __forceinline__ float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }

// ---------------------------------------------------------------------------
// Per-cell radar fields from the species' mass and number (polarimetry.py's scattering tables: spheroids of each
// size with their shapes, canting and dielectric factors, melting and freezing).
// in : dbz (the scheme's 10-cm reflectivity, or null), T (K), rho (kg/m3), qr, nr, qs, ns, qg, ng (per kg),
//      qc (cloud water per kg, or null), w (m/s at cell centres), h0 (each column's 0 C height, m), zlev (the
//      levels' heights), d0r (the size-sorted rain's D0 (mm) on the lowest nks levels, 0 = the scheme's; or null)
// out: zh, zv (linear mm6/m3), rz (rho_hv sqrt(zh zv): adds up over a beam to the mixture's rho_hv), kdp (deg/km at
//      S band), vt (m/s, Z-weighted), ahi (hail's attenuation index, attenuation_coefficients), dh (the largest
//      stones, mm; 0 where the echo is not hail's)
__device__ void pol_lut(const float* tab, const float* pg, int np, float lnlo, float lnhi, float d0, float p, float* o)
{
    float fj = clampf((logf(fmaxf(d0, 1.0e-3f)) - lnlo) / (lnhi - lnlo) * (POL_ND0 - 1), 0.0f, POL_ND0 - 1.001f);
    int j = (int)fj;
    float tj = fj - j;
    int k = 0;
    float tk = 0.0f;
    if (p >= pg[np - 1]) { k = np - 2; tk = 1.0f; }
    else if (p > pg[0]) {
        while (k < np - 2 && pg[k + 1] < p) ++k;
        tk = (p - pg[k]) / (pg[k + 1] - pg[k]);
    }
    const float* a = tab + ((long long)k * POL_ND0 + j) * 4;
    const float* b = a + POL_ND0 * 4;
    for (int c = 0; c < 4; ++c) {
        float lo = a[c] + (a[c + 4] - a[c]) * tj, hi = b[c] + (b[c + 4] - b[c]) * tj;
        o[c] = lo + (hi - lo) * tk;
    }
}

extern "C" __global__ void radar_fields(
    const float* dbz, const float* T, const float* rho,
    const float* qr, const float* nr, const float* qs, const float* ns,
    const float* qg, const float* ng, const float* qc, const float* wv,
    const float* h0, const float* zlev, const float* d0r, int nks, int nx, int ny,
    const float* train, const float* tsnow, const float* trime,
    float* zh, float* zv, float* rz, float* kdp, float* vt, float* ahi, float* dh, long long n)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    long long nc = (long long)nx * ny;
    int k = (int)(id / nc);
    long long col = id % nc;
    // dbz == nullptr: no scheme reflectivity -- Z is the species' own sum
    float Z = dbz ? ((dbz[id] > -30.0f) ? exp10f(0.1f * dbz[id]) : 0.0f) : -1.0f;
    float r = fmaxf(rho[id], 0.05f);
    float t = T[id];
    float dens = powf(1.2f / r, 0.4f);
    float above = zlev[k] - h0[col];                // m above the 0 C level (negative: below it)
    float o[4];
    // rain: gamma (mu = 2) holding the scheme's mass; its D0 from the scheme's number, or the size sorting's
    float zr = 0.0f, zvr = 0.0f, zxr = 0.0f, kr = 0.0f, vr = 0.0f;
    float q = qr[id], nn = nr[id];
    if (q > 1.0e-6f && nn > 1.0f) {
        float nv = nn * r;
        float lam = cbrtf(PI_F * 1000.0f * nv / (r * q));
        lam = clampf(lam, 357.0f, 5.0e4f);              // Morrison's own bounds: mean diameter 20 um - 2.8 mm
        // two-moment schemes over-sort rain (Dawson et al. 2014): a few big drops would read as D0 up to ~10 mm and
        // ZDR 5+ dB across whole forward flanks, so the scheme's own D0 is held to 5 mm; the sorting computed from
        // the storm-relative winds (rain_size_sorting) takes its place where it brought the rain down
        float d0 = fminf(2.63f / lam * 1000.0f, 5.0f);
        if (d0r && k < nks && d0r[id] > 0.0f) d0 = clampf(d0r[id], 0.15f, 5.5f);
        float W = r * q * 1000.0f;                      // g/m3
        float L = 5.67f / d0;                           // 1/mm
        float L2 = L * L;
        float N0 = W * L2 * L2 * L2 / 0.0628319f;        // per m3 per mm^3: pi/6 x 1e-3 g/mm3 x Gamma(6)
        // supercooled: lofted drops freeze in a time growing as D^2 (zeta: e-folds of a 1 mm drop since the 0 C level,
        // lofted at the updraft's speed, at least 3 m/s: liquid the scheme keeps outside updrafts is not all old)
        float zeta = 0.0f;
        if (above > 0.0f) zeta = clampf(above / fmaxf(wv ? wv[id] : 0.0f, 3.0f) * (273.15f - t) / 33.0f, 0.0f, 30.0f);
        pol_lut(train, RAIN_P, RAIN_NP, RAIN_LO, RAIN_HI, d0, zeta, o);
        float s7 = N0 * powf(d0, 9.0f), s4 = N0 * powf(d0, 6.0f);
        zr = o[0] * s7; zvr = o[1] * s7; zxr = o[2] * s7; kr = o[3] * s4;
        float lx = 1000.0f * L / 2.154f;                // the exponential's slope (1/m) for the fall speed below
        float x = lx / (lx + 600.0f);
        float x2 = x * x;
        vr = (9.65f - 10.3f * x2 * x2 * x2 * x) * dens;                        // Z-weighted
    }
    // snow: exponential aggregates (rho_s = 100), melting through MELT_LAYER below the 0 C level: the bright band
    float zs = 0.0f, zvs = 0.0f, zxs = 0.0f, ks = 0.0f;
    q = qs[id]; nn = ns[id];
    if (q > 1.0e-6f && nn > 1.0f) {
        float nv = nn * r;
        float lam = cbrtf(PI_F * 100.0f * nv / (r * q));
        float lc = clampf(lam, 300.0f, 2.0e4f);
        if (lc != lam) { lam = lc; nv = lam * lam * lam * r * q / (PI_F * 100.0f); }
        float Lm = lam / 1000.0f, d0 = 3.67f / Lm, N0 = nv * Lm;
        float fm = above < 0.0f ? clampf(-above / MELT_LAYER, 0.0f, 1.0f) : 0.0f;
        pol_lut(tsnow, SNOW_P, SNOW_NP, SNOW_LO, SNOW_HI, d0, fm, o);
        float s7 = N0 * powf(d0, 7.0f);
        zs = o[0] * s7; zvs = o[1] * s7; zxs = o[2] * s7; ks = o[3] * N0 * powf(d0, 4.0f);
    }
    // graupel and hail: exponential, melting below the 0 C level, wet growth above it where the supercooled water
    // passes the Schumann-Ludlam limit (more of it the colder: ~1 g/m3 at -3 C, 5 at -20 C)
    float zg = 0.0f, zvg = 0.0f, zxg = 0.0f, kg = 0.0f, vg = 0.0f, Lg = 0.0f, N0g = 0.0f, dzg = 0.0f, Lg0 = 0.0f;
    q = qg[id]; nn = ng[id];
    if (q > 1.0e-6f && nn > 1.0e-3f) {
        float nv = nn * r;
        float lam = cbrtf(PI_F * 900.0f * nv / (r * q));
        float lc = clampf(lam, 100.0f, 2.0e4f);
        if (lc != lam) { lam = lc; nv = lam * lam * lam * r * q / (PI_F * 900.0f); }
        Lg0 = Lg = lam / 1000.0f;
        N0g = nv * Lg;
        if (above < 0.0f) dzg = -above;
        else {
            float lwc = (qr[id] + (qc ? qc[id] : 0.0f)) * r * 1000.0f;
            float crit = 0.3f + 0.25f * (273.15f - t);
            dzg = WETGROW_DZ * clampf((lwc - crit) / crit, 0.0f, 1.0f);
        }
        float d0 = 3.67f / Lg;
        pol_lut(trime, RIME_P, RIME_NP, RIME_LO, RIME_HI, d0, dzg, o);
        float s7 = N0g * powf(d0, 7.0f);
        zg = o[0] * s7; zvg = o[1] * s7; zxg = o[2] * s7; kg = o[3] * N0g * powf(d0, 4.0f);
    }
    float zsum = zr + zs + zg;
    // the scheme's own Z above the species' sum where there is rimed ice: its graupel and hail are bigger than the
    // fixed-intercept guess (Thompson's, by ~10 dB in cores).  The rimed ice's distribution is widened to bigger
    // stones (fewer of them, the same mass: lambda as Z^(-1/3)) until it holds its share of the excess -- its share
    // of the precipitation's mass: a trace of graupel in rain is not a hail core -- so a hail core's ZDR, rho_hv and
    // KDP are those of stones that big, and the largest of them (dh) are what the TBSS sees
    float mg = qg[id] / fmaxf(qr[id] + qs[id] + qg[id], 1.0e-9f);
    if (zg > 0.0f && Z > zsum && mg > 0.05f) {
        float zt = zg + (Z - zsum) * mg;
        for (int it = 0; it < 3; ++it) {
            Lg = fmaxf(Lg * cbrtf(zg / zt), 3.67f / RIME_DMAX);
            float d0 = 3.67f / Lg, N0 = N0g * powf(Lg / Lg0, 4.0f);
            pol_lut(trime, RIME_P, RIME_NP, RIME_LO, RIME_HI, d0, dzg, o);
            float s7 = N0 * powf(d0, 7.0f);
            zg = o[0] * s7; zvg = o[1] * s7; zxg = o[2] * s7; kg = o[3] * N0 * powf(d0, 4.0f);
        }
        float f = zt / fmaxf(zg, 1.0e-12f);             // exactly the excess: the scheme's Z
        zg = zt; zvg *= f; zxg *= f; kg *= f;
        zsum = zr + zs + zg;
    }
    if (Z < 0.0f) Z = zsum;
    if (Z <= 0.0f || zsum <= 0.0f) {
        zh[id] = Z; zv[id] = Z; rz[id] = 0.99f * Z; kdp[id] = kr + ks + kg; vt[id] = 0.0f; ahi[id] = 0.0f; dh[id] = 0.0f;
        return;
    }
    if (zg > 0.0f) vg = 114.5f * 1.0587f * sqrtf(7.0f) / sqrtf(Lg * 1000.0f) * sqrtf(1.2f / r);   // ~ G(7.5)/G(7) lam^-0.5
    // the scheme's Z sets the magnitude; the species' mix sets ZDR, rho_hv and the fall speed
    float s = Z / zsum;
    zh[id] = Z;
    zv[id] = (zvr + zvs + zvg) * s;
    rz[id] = (zxr + zxs + zxg) * s;
    kdp[id] = kr + ks + kg;                             // the species' own: KDP follows their mass, not Z
    vt[id] = (zr * vr + zs * 1.0f * dens + zg * vg) / zsum;
    float fg = zg / zsum, zgs = zg * s;
    ahi[id] = (zgs > 1.0e3f) ? powf(zgs * 1.0e-6f, 0.6f) * (0.3f + 0.7f * clampf(dzg / 1500.0f, 0.0f, 1.0f)) : 0.0f;
    float nt = (zg > 0.0f) ? N0g * powf(Lg / Lg0, 4.0f) / Lg : 0.0f;    // stones per m3
    dh[id] = (fg > 0.2f && nt > HAIL_NMIN) ? fminf(logf(nt / HAIL_NMIN) / Lg, 150.0f) : 0.0f;
}
// ---------------------------------------------------------------------------
// Sample one sweep from one patch.  Gate (ray, gate) at range r0 + g*dr.
struct SweepArgs {
    float lat0, lon0;              // radar (rad)
    float h0;                      // antenna height AGL (m)
    float elev;                    // rad
    float az0, daz;                // rad, first radial centre and spacing
    float r0, dr;                  // m
    int nrad, ngate;
    // projection
    float pn, pF, prho0, plon0, pR;
    // patch
    float x0, y0, dx;              // west/south edge (world m)
    int nx, ny, nz;
    float ztop;
    int nvort;                     // sub-grid tornadoes (add_debris): x, y, peak wind, core radius, reach, full-strength top,
                                   // how far their winds have grown in (0..1)
    int nvk, nvr;                  // their tables of the model's own tangential wind: levels, radii
    float ca_z0, ca_top;           // clear air (insects, Bragg): linear Z near the ground (0: none), layer top (m)
    float bw;                      // the radar's beamwidth (rad)
    float gx0, gy0, gdx;           // terrain raster around the radar (beam_block): first cell centre (world m), spacing
    int gn;                        // its cells a side (0: flat ground)
    int ndeb;                      // tornadoes with debris (apply_debris); 0 for a DOW
    int hole;                      // draw the tornadoes' weak-echo holes (vortex_hole): DOWs only
    int nsl;                       // the antenna's vertical sidelobes sampled (antenna_sidelobes): elevation offsets
    float sloff[SL_MAX];           // (beamwidths) and their two-way weights for H, V and the H-V correlation, against
    float slh[SL_MAX], slv[SL_MAX], slx[SL_MAX];   // a main-beam sub-beam's 1 on its axis
};

__device__ __forceinline__ float lerp(float a, float b, float t) { return a + (b - a) * t; }

// Where a gate's centre beam is over the ground: distance along the ground, lat/lon, world x/y and the
// projection's rotation there (Lambert)
struct GatePos { float s, lat, dlon, x, y, th; };
__device__ GatePos gate_pos(const SweepArgs& a, float R, float az)
{
    GatePos p;
    float hc = sqrtf(R * R + KE * KE + 2.0f * R * KE * sinf(a.elev)) - KE + a.h0;
    p.s = KE * asinf(R * cosf(a.elev) / (KE + hc));
    float del = p.s / a.pR;
    float sl0 = sinf(a.lat0), cl0 = cosf(a.lat0);
    float sla = sl0 * cosf(del) + cl0 * sinf(del) * cosf(az);
    p.lat = asinf(clampf(sla, -1.0f, 1.0f));
    p.dlon = atan2f(sinf(az) * sinf(del) * cl0, cosf(del) - sl0 * sla);
    float rho = a.pR * a.pF / powf(tanf(0.25f * PI_F + 0.5f * p.lat), a.pn);
    p.th = a.pn * (a.lon0 + p.dlon - a.plon0);
    p.x = rho * sinf(p.th);
    p.y = a.prho0 - rho * cosf(p.th);
    return p;
}

// Ground height (m above the model's zero) on the radar's terrain raster, bilinear; 0 off it
__device__ float ground_at(const float* g, const SweepArgs& a, float x, float y)
{
    float fi = (x - a.gx0) / a.gdx, fj = (y - a.gy0) / a.gdx;
    if (!(fi >= 0.0f) || !(fj >= 0.0f) || !(fi < (float)(a.gn - 1)) || !(fj < (float)(a.gn - 1))) return 0.0f;
    int i = (int)fi, j = (int)fj;
    float ti = fi - i, tj = fj - j;
    const float* r0 = g + (long long)j * a.gn + i;
    return lerp(lerp(r0[0], r0[1], ti), lerp(r0[a.gn], r0[a.gn + 1], ti), tj);
}

// Terrain blocking each radial (one thread a radial, out along it): bit sb of blk[gate] is set once sub-beam sb
// has met the ground -- the beam is blocked from there on, its power lost (partial blocking dims the echo)
extern "C" __global__ void beam_block(SweepArgs a, const float* g, unsigned char* blk)
{
    int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= a.nrad) return;
    float az = a.az0 + ray * a.daz;
    unsigned int b = 0;
    for (int gi = 0; gi < a.ngate; ++gi) {
        float R = a.r0 + gi * a.dr;
        if (b != 31u) {
            GatePos p = gate_pos(a, R, az);
            float hg = ground_at(g, a, p.x, p.y);
            for (int sb = 0; sb < 5; ++sb) {
                float el = a.elev + SUBOFF[sb] * a.bw;
                float h = sqrtf(R * R + KE * KE + 2.0f * R * KE * sinf(el)) - KE + a.h0;
                if (h < hg) b |= 1u << sb;
            }
        }
        blk[(long long)ray * a.ngate + gi] = (unsigned char)b;
    }
}

// Clear-air echo (clear_air_z below, the same formula): insects and Bragg scatter in the boundary
// layer, full strength to 0.4 of its top, 20 dB weaker at the top, gone 600 m above, patchy by +-3 dB
__device__ float clear_air(float z0, float top, float h, float x, float y)
{
    if (z0 <= 0.0f || h > top + 600.0f) return 0.0f;
    float a = fminf(fmaxf((h - 0.4f * top) / (0.6f * top), 0.0f), 1.0f);
    float b = fminf(fmaxf((h - top) / 600.0f, 0.0f), 1.0f);
    float db = -20.0f * a * a * (3.0f - 2.0f * a) - 15.0f * b * b * (3.0f - 2.0f * b)
             + 3.0f * (0.6f * sinf(x * 2.7318e-4f + 1.3f) * sinf(y * 2.0268e-4f + 0.4f)
                       + 0.4f * sinf((x + y) * 5.7120e-4f + 2.1f));
    return z0 * exp10f(0.1f * db);
}

// A tornado the grid cannot hold.  Within its reach the grid smears it into a vortex 3-4 cells
// wide; the radar sees the tornado instead: the model's axisymmetric tangential wind about it
// (vtab: per tornado, per model level, on nvr radii from 0 to the reach) is replaced by the
// tornado's (Rankine inside the core, falling off as r^-0.8 outside) where that is stronger, wholly inside half the reach
// and blending back into the model's at the reach; full strength up to its top, gone 2 km higher.
// The model's inflow, the storm's motion, the shear and any asymmetry stay.  Its peak inbound and
// outbound winds sit in neighbouring radials beyond ~50 km: the gate-to-gate couplet of a TVS.  A
// tornado just found grows in, and one lost dies away, over ~45 s (V[6]), not at once.
__device__ void add_tornado_wind(const float* vort, const float* vtab, int nvort, int nvk, int nvr,
                                 float x, float y, float h, int k, float tk, float* u, float* v)
{
    for (int q = 0; q < nvort; ++q) {
        const float* V = vort + 7 * q;
        float ex = x - V[0], ey = y - V[1];
        float r = sqrtf(ex * ex + ey * ey);
        if (r >= V[4] || r < 1.0f) continue;
        // strongest at the ground, TVS_ALOFT of that at its full-strength top, fading out over 2 km above
        float fz = h <= V[5] ? 1.0f - (1.0f - TVS_ALOFT) * h / V[5]
                             : TVS_ALOFT * fmaxf(0.0f, 1.0f - (h - V[5]) / 2000.0f);
        if (fz <= 0.0f) continue;
        float sg = V[2] < 0.0f ? -1.0f : 1.0f, pk = fabsf(V[2]);    // clockwise in the southern hemisphere
        float vt = r < V[3] ? pk * r / V[3] : pk * powf(V[3] / r, 0.8f);
        // the tornado cyclone round it (TC_FRAC): the broad, full lobes of a couplet seen from far off
        float rc = TC_CORE_X * V[3];
        vt = fmaxf(vt, TC_FRAC * pk * (r < rc ? r / rc : powf(rc / r, TC_DECAY)));
        float fr = r / V[4] * (nvr - 1);
        int j = min((int)fr, nvr - 2);
        float tj = fr - j;
        int k0 = min(k, nvk - 1), k1 = min(k + 1, nvk - 1);
        const float* T = vtab + (long long)q * nvk * nvr;
        float vm = lerp(lerp(T[k0 * nvr + j], T[k0 * nvr + j + 1], tj),
                        lerp(T[k1 * nvr + j], T[k1 * nvr + j + 1], tj), tk);
        float s = fmaxf(0.0f, 2.0f * r / V[4] - 1.0f);
        // never weaker than the model's own vortex there: the tornado sharpens it, it does not take it away
        float d = V[6] * fz * (1.0f - s * s * (3.0f - 2.0f * s)) * fmaxf(vt - vm, 0.0f);
        *u -= sg * d * ey / r;             // cyclonic: counter-clockwise (north), clockwise (south)
        *v += sg * d * ex / r;
    }
}

// The tornado's weak-echo hole: its winds centrifuge rain and debris out of the core, so the echo has an eye
// there (Bluestein et al.'s and Wurman's close-range data: ~1-1.2 core radii across, 10-20 dB deep, through the
// tornado's depth, the debris ring around it).  The fraction of the echo left at (x, y, h): 1 outside, down to
// 10^(-depth/10) on the axis, depth 8 dB for a 35 m/s tornado to 22 dB from 80 m/s, grown in with its winds
// (V[6]) and fading out above its full-strength top like them.  ZDR and CC stay (Zh, Zv and rho Z alike).
// Drawn for DOWs only (SweepArgs.hole, the user's choice): a DOW a few km away sees the eye.
__device__ float vortex_hole(const float* vort, int nvort, float x, float y, float h)
{
    float keep = 1.0f;
    for (int q = 0; q < nvort; ++q) {
        const float* V = vort + 7 * q;
        float ex = x - V[0], ey = y - V[1];
        float rh = HOLE_R * V[3];
        float r2 = (ex * ex + ey * ey) / (rh * rh);
        if (r2 >= 9.0f) continue;
        float fz = h <= V[5] ? 1.0f : fmaxf(0.0f, 1.0f - (h - V[5]) / 2000.0f);
        float st = fminf(fmaxf((fabsf(V[2]) - 35.0f) / 45.0f, 0.0f), 1.0f);
        float depth = (HOLE_DB0 + (HOLE_DB1 - HOLE_DB0) * st) * V[6] * fz;
        keep *= 1.0f - (1.0f - exp10f(-0.1f * depth)) * expf(-r2);
    }
    return keep;
}

// The tornadoes' debris (DebrisGrid) at world (x, y), level k (tk toward k + 1), added to the rain's echo there: it takes
// over the share cl of it, never dimmer than what it displaced.  Dg: each grid's corner and spacing (m); Dn: its nx,
// ny, levels and where it starts in D (Z, share, Zv / Z and rho sqrt(Zh Zv) / Z per point)
__device__ void apply_debris(const float* Dg, const long long* Dn, const float* D, int ndeb,
                             float x, float y, int k, float tk, float* Z, float* Zv, float* rZ)
{
    for (int q = 0; q < ndeb; ++q) {
        const float* G = Dg + 3 * q;
        const long long* N = Dn + 4 * q;
        int nx = (int)N[0], ny = (int)N[1], nk = (int)N[2];
        float fi = (x - G[0]) / G[2] - 0.5f, fj = (y - G[1]) / G[2] - 0.5f;
        if (k >= nk || !(fi >= 0.0f) || !(fj >= 0.0f) || !(fi < (float)nx) || !(fj < (float)ny)) continue;
        int i = (int)fi, j = (int)fj;
        if (i >= nx - 1 || j >= ny - 1) continue;
        float ti = fi - i, tj = fj - j, d[4];
        const float* A = D + N[3] + 4 * (((long long)k * ny + j) * nx + i);
        const float* B = k + 1 < nk ? A + 4 * (long long)nx * ny : A;
        for (int c = 0; c < 4; ++c) {
            float a = lerp(lerp(A[c], A[c + 4], ti), lerp(A[4 * nx + c], A[4 * nx + c + 4], ti), tj);
            float b = lerp(lerp(B[c], B[c + 4], ti), lerp(B[4 * nx + c], B[4 * nx + c + 4], ti), tj);
            d[c] = lerp(a, b, tk);
        }
        float e = fmaxf(d[0], d[1] * *Z), keep = 1.0f - d[1];
        if (e < 1.0e-4f) continue;
        *Z = *Z * keep + e;
        *Zv = *Zv * keep + e * d[2];
        *rZ = *rZ * keep + e * d[3];
    }
}

__device__ float tri(const float* f, int nx, int ny, int i, int j, int k, float fi, float fj, float fk, int nz)
{
    long long s = (long long)nx * ny;
    long long b0 = (long long)k * s + (long long)j * nx + i;
    int k1 = (k + 1 < nz) ? 1 : 0;
    long long b1 = b0 + k1 * s;
    float c00 = lerp(f[b0], f[b0 + 1], fi), c01 = lerp(f[b0 + nx], f[b0 + nx + 1], fi);
    float c10 = lerp(f[b1], f[b1 + 1], fi), c11 = lerp(f[b1 + nx], f[b1 + nx + 1], fi);
    return lerp(lerp(c00, c01, fj), lerp(c10, c11, fj), fk);
}

// lzh, lzv, lrz: the natural logs of Zh, Zv and rho_hv sqrt(Zh Zv) (PatchRadarFields.finish): between
// the model's cells the echo is interpolated in dB, as its values span powers of ten.  Interpolated
// as power, a 60 dBZ cell next to a 20 dBZ one reads 57 dBZ halfway: every echo swelled by about half a
// cell on each side, hooks blunted and inflow notches filled.  The beam still adds up power.
// The level a height falls on (k, and tk toward k + 1) on the flat levels zh_h
__device__ __forceinline__ void level_at(const float* zh_h, int nz, float h, int* k, float* tk)
{
    if (h <= zh_h[0]) { *k = 0; *tk = 0.0f; return; }
    if (h >= zh_h[nz - 1]) { *k = nz - 1; *tk = 0.0f; return; }
    int lo = 0, hi = nz - 1;
    while (hi - lo > 1) { int m = (lo + hi) >> 1; if (zh_h[m] <= h) lo = m; else hi = m; }
    *k = lo; *tk = (h - zh_h[lo]) / (zh_h[lo + 1] - zh_h[lo]);
}

// One azimuth of a gate's beam (sample_sweep), its share of the beam across azimuth ``wm``, added to the gate's sums o.
// ``sl``: this azimuth also samples the antenna's vertical sidelobes (SweepArgs.sloff): what an intense core above or
// below the beam sends back through them, into the sums' sidelobe channels (o[12..16])
__device__ void sample_at(
    const SweepArgs& a, const float* zh_h, const float* lzh, const float* lzv, const float* lrz,
    const float* kdp, const float* vt, const float* uc, const float* vc, const float* wc,
    const float* tke, const float* ahi, const float* dh, const float* vort, const float* vtab, const float* hg,
    const float* Dg, const long long* Dn, const float* D, unsigned int blocked, float R, float az, float wm, bool sl, float* o)
{
    GatePos gp = gate_pos(a, R, az);
    float s = gp.s, lat = gp.lat, dlon = gp.dlon, th = gp.th, x = gp.x, y = gp.y;
    float sl0 = sinf(a.lat0), cl0 = cosf(a.lat0);
    float fi = (x - a.x0) / a.dx - 0.5f, fj = (y - a.y0) / a.dx - 0.5f;
    // beam direction at the gate, in grid coordinates
    float bb = atan2f(sinf(-dlon) * cl0, cosf(lat) * sl0 - sinf(lat) * cl0 * cosf(-dlon)) + PI_F;
    float azg = bb - th;
    float sa = sinf(azg), ca = cosf(azg);
    float elloc = a.elev + s / KE;
    float ce = cosf(elloc), se = sinf(elloc);
    // Integer bounds (NaN-safe): the interpolation reads cells i..i+1, j..j+1, so i and j
    // must be below nx-1 and ny-1.  A float test against nx - 1.000001f rounds to nx - 1
    // for large patches and let a gate on the last row read past the end of the array.
    if (!(fi >= 0.0f) || !(fj >= 0.0f) || !(fi < (float)a.nx) || !(fj < (float)a.ny)) return;
    int i = (int)fi, j = (int)fj;
    if (i >= a.nx - 1 || j >= a.ny - 1) return;
    float ti = fi - i, tj = fj - j;
    // the ground under the gate; the model's levels are squeezed over it (sigma), so the beam's height above it is
    // stretched back to the flat levels zh_h
    float hgr = hg ? lerp(lerp(hg[j * a.nx + i], hg[j * a.nx + i + 1], ti),
                          lerp(hg[(j + 1) * a.nx + i], hg[(j + 1) * a.nx + i + 1], ti), tj) : 0.0f;
    for (int sb = 0; sb < 5; ++sb) {
        float off = SUBOFF[sb] * a.bw;
        float wgt = wm * expf(-TWO_WAY * SUBOFF[sb] * SUBOFF[sb]);
        float el = a.elev + off;
        if ((blocked >> sb) & 1u) continue;               // this sub-beam hit the terrain nearer the radar
        float hm = sqrtf(R * R + KE * KE + 2.0f * R * KE * sinf(el)) - KE + a.h0;
        if (hm < hgr || hm > a.ztop) continue;            // below ground / above the model
        float h = hg ? (hm - hgr) / (1.0f - hgr / a.ztop) : hm;
        int k; float tk;
        level_at(zh_h, a.nz, h, &k, &tk);
        o[0] += wgt;                                   // this gate is inside a patch
        float lz = tri(lzh, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float Za = clear_air(a.ca_z0, a.ca_top, h, x, y);
        if (lz < LZ_MIN && Za < 1.0e-4f && a.ndeb == 0) continue;    // below -40 dBZ and no clear air: no echo
        float Z = 0.0f, Zv = 0.0f, rZ = 0.0f;
        if (lz >= LZ_MIN) {
            Z = expf(lz);
            Zv = expf(tri(lzv, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz));
            rZ = expf(tri(lrz, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz));
        }
        if (a.ndeb > 0) {
            apply_debris(Dg, Dn, D, a.ndeb, x, y, k, tk, &Z, &Zv, &rZ);
            if (Z == 0.0f && Za < 1.0e-4f) continue;
        }
        float kd = tri(kdp, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float v_t = tri(vt, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float u = tri(uc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float v = tri(vc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float w = tri(wc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float tk2 = tke ? tri(tke, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz) : 0.0f;
        if (a.nvort > 0) {
            add_tornado_wind(vort, vtab, a.nvort, a.nvk, a.nvr, x, y, h, k, tk, &u, &v);
            if (a.hole) {
                float keep = vortex_hole(vort, a.nvort, x, y, h);
                Z *= keep; Zv *= keep; rZ *= keep;
            }
        }
        if (Z == 0.0f) { Zv = 0.0f; rZ = 0.0f; }
        float va = (u * sa + v * ca) * ce + w * se;      // the air's own: insects and Bragg do not fall
        float vr = va - v_t * se;
        float wz = wgt * Z, wa = wgt * Za;
        o[1] += wz; o[2] += wgt * Zv; o[3] += wgt * rZ;
        o[4] += wz * vr; o[5] += wz * vr * vr; o[6] += wgt * kd; o[7] += wz * tk2;
        // the clear air's own radial wind, weighted through the boundary layer: what the
        // contamination layer's insects carry (add_contamination)
        o[8] += wa; o[9] += wa * va;
        // what the path loses to hail (attenuation_coefficients), and the hail's size, weighted by its echo (the TBSS)
        o[10] += wgt * tri(ahi, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        if (Z > 0.0f) o[11] += wz * tri(dh, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
    }
    if (!sl) return;
    for (int q = 0; q < a.nsl; ++q) {
        float el = a.elev + a.sloff[q] * a.bw;
        float hm = sqrtf(R * R + KE * KE + 2.0f * R * KE * sinf(el)) - KE + a.h0;
        if (hm < hgr || hm > a.ztop) continue;            // into the ground: its clutter is add_contamination's
        float h = hg ? (hm - hgr) / (1.0f - hgr / a.ztop) : hm;
        int k; float tk;
        level_at(zh_h, a.nz, h, &k, &tk);
        float lz = tri(lzh, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        if (lz < LZ_SIDELOBE) continue;                   // too weak to show 50+ dB down
        float Z = expf(lz);
        float Zv = expf(tri(lzv, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz));
        float rZ = expf(tri(lrz, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz));
        float u = tri(uc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float v = tri(vc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float w = tri(wc, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float v_t = tri(vt, a.nx, a.ny, i, j, k, ti, tj, tk, a.nz);
        float e2 = el + s / KE;
        float vr = (u * sa + v * ca) * cosf(e2) + (w - v_t) * sinf(e2);
        float wz = a.slh[q] * Z;
        o[12] += wz; o[13] += a.slv[q] * Zv; o[14] += a.slx[q] * rZ; o[15] += wz * vr; o[16] += wz * vr * vr;
    }
}

extern "C" __global__ void sample_sweep(
    SweepArgs a, const float* zh_h, const float* lzh, const float* lzv, const float* lrz,
    const float* kdp, const float* vt, const float* uc, const float* vc, const float* wc,
    const float* tke, const float* ahi, const float* dh, const float* vort, const float* vtab,
    const float* Dg, const long long* Dn, const float* D,      // the tornadoes' debris (apply_debris)
    const float* hg, const unsigned char* blk,   // over terrain: the patch's ground (m above the model's zero), beam_block's
    float* acc)   // per gate, NCH sums: [wsum_all, Zsum, Zvsum, rZsum, VZ, V2Z, kdp*w, tkeZ, air weight, air VR,
                  // hail attenuation*w, hail size*Z, the vertical sidelobes' Zh, Zv, rZ, VZ, V2Z]
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)a.nrad * a.ngate;
    if (id >= n) return;
    int ray = id / a.ngate, g = id % a.ngate;
    float R = a.r0 + g * a.dr;
    float az = a.az0 + ray * a.daz;
    // centre beam: ground distance, gate lat/lon (great circle on R) and world metres (Lambert)
    unsigned int blocked = blk ? blk[id] : 0u;
    float* o = acc + id * NCH;
    // Across the radial's own width the beam is sampled at SUBAZ azimuths (a cell of the patch or a tornado's core
    // apart, at most SUBAZ_MAX), each weighed by the antenna's two-way pattern: one line down the beam's centre
    // caught a nest's or a tornado's small core whole on one radial and missed it on the next -- a couplet
    // 2-3 radials wide, jagged, and far stronger than the 1-2 km beam a radar has at 100 km can see.
    GatePos gc = gate_pos(a, R, az);
    float span = R * a.daz;                              // m across the radial at this range
    float scale = a.dx;
    for (int q = 0; q < a.nvort; ++q) {
        const float* V = vort + 7 * q;
        float ex = gc.x - V[0], ey = gc.y - V[1];
        if (ex * ex + ey * ey < (V[4] + span) * (V[4] + span)) scale = fminf(scale, fmaxf(V[3], 40.0f));
    }
    for (int q = 0; q < a.ndeb; ++q) {                   // the debris' shape is a few hundred metres fine
        const float* G = Dg + 3 * q;
        const long long* N = Dn + 4 * q;
        if (gc.x > G[0] - span && gc.x < G[0] + N[0] * G[2] + span && gc.y > G[1] - span && gc.y < G[1] + N[1] * G[2] + span)
            scale = fminf(scale, 2.0f * G[2]);
    }
    int nsub = (int)ceilf(span / (SUBAZ_SPACING * scale));
    nsub = nsub < 1 ? 1 : (nsub > SUBAZ_MAX ? SUBAZ_MAX : nsub);
    float wt = 0.0f;
    for (int m = 0; m < nsub; ++m) {
        float off = ((m + 0.5f) / nsub - 0.5f) * a.daz / a.bw;
        wt += expf(-TWO_WAY * off * off);
    }
    for (int m = 0; m < nsub; ++m) {
        float off = ((m + 0.5f) / nsub - 0.5f) * a.daz;
        float q = off / a.bw;
        sample_at(a, zh_h, lzh, lzv, lrz, kdp, vt, uc, vc, wc, tke, ahi, dh, vort, vtab, hg, Dg, Dn, D, blocked,
                  R, az + off, expf(-TWO_WAY * q * q) / wt, m == nsub / 2, o);
    }
}
"""


def _sweep_struct_dtype():
    return np.dtype([
        ("lat0", "f4"), ("lon0", "f4"), ("h0", "f4"), ("elev", "f4"), ("az0", "f4"), ("daz", "f4"),
        ("r0", "f4"), ("dr", "f4"), ("nrad", "i4"), ("ngate", "i4"),
        ("pn", "f4"), ("pF", "f4"), ("prho0", "f4"), ("plon0", "f4"), ("pR", "f4"),
        ("x0", "f4"), ("y0", "f4"), ("dx", "f4"), ("nx", "i4"), ("ny", "i4"), ("nz", "i4"),
        ("ztop", "f4"), ("nvort", "i4"), ("nvk", "i4"), ("nvr", "i4"), ("ca_z0", "f4"), ("ca_top", "f4"), ("bw", "f4"),
        ("gx0", "f4"), ("gy0", "f4"), ("gdx", "f4"), ("gn", "i4"), ("ndeb", "i4"), ("hole", "i4"),
        ("nsl", "i4"), ("sloff", "f4", (SL_MAX,)), ("slh", "f4", (SL_MAX,)), ("slv", "f4", (SL_MAX,)),
        ("slx", "f4", (SL_MAX,)),
    ], align=True)


GROUND_REACH = 470000.0           # m: the terrain raster around a radar (beam_block) reaches this far
GROUND_DX = 1000.0                # m: its spacing (the terrain data is ~1 km)


def ground_raster(radar: Radar, terrain):
    """The terrain around a radar for beam_block (model ground heights, m above the model's zero, on the device)
    and the radar's own ground there: (raster, x0, y0, dx, n, ground).  Made once per radar and terrain."""
    import cupy as cp
    key = (round(radar.x), round(radar.y))
    got = getattr(radar, "_ground", None)
    # the terrain itself, not id(terrain): a new terrain could take a freed one's address and keep its raster
    if got is None or got[0] != key or got[-1] is not terrain:
        n = int(2 * GROUND_REACH / GROUND_DX) + 1
        x0, y0 = radar.x - GROUND_REACH, radar.y - GROUND_REACH
        X, Y = np.meshgrid(x0 + np.arange(n) * GROUND_DX, y0 + np.arange(n) * GROUND_DX)
        g = cp.asarray(terrain.height(X, Y), dtype=cp.float32)
        h = float(terrain.height(np.array([radar.x]), np.array([radar.y]))[0])
        radar._ground = got = (key, g, x0, y0, GROUND_DX, n, h, terrain)
    return got[1:-1]


_MOD = {}
HOLE_R = 1.1                       # x the tornado's core radius: the weak-echo hole's e-folding radius (vortex_hole)
HOLE_DB = (8.0, 22.0)              # dB deep on its axis: a 35 m/s tornado .. 80 m/s and up
# The beam across azimuth (the user, 2026-11-15, of an EF5's couplet: "fix the couplet colors clipping and incomplete
# data, we need more smoother TVSs").  Each radial is sampled at azimuths SUBAZ_SPACING x the patch's cell (or a
# tornado's core radius, near one) apart across its own width, up to SUBAZ_MAX of them (sample_sweep), so a small
# vortex is averaged over the beam as a real one is: a smooth couplet a few radials wide, its peaks what a 1-2 km
# beam reads, instead of a 170 kt gate on one radial and nothing on the next.
SUBAZ_SPACING = 2.0           # a grid's smallest features are ~4 cells across: 2 samples on each (one on a coarse
SUBAZ_MAX = 8                 # grid's radial out to its range limit, so a whole-domain sweep costs no more)
NCH = 17                      # sums per gate (sample_sweep)
# The species' states the polarimetric tables read (polarimetry.py): the melting layer's depth for snow (fully melted
# this far below the 0 C level: a +3 C wet-bulb at a typical lapse rate), the water coat wet growth gives graupel and
# hail (as that of stones fallen this far below the 0 C level, WETGROW_DZ at twice the Schumann-Ludlam water), the
# largest median size rimed ice is widened to (mm), and the rarest stones counted for the largest size (per m3)
MELT_LAYER = 500.0            # m
WETGROW_DZ = 1500.0           # m
RIME_DMAX = 60.0              # mm
HAIL_NMIN = 1.0e-3            # per m3


def _module():
    import cupy as cp
    if "m" not in _MOD:
        from . import polarimetry as pol
        src = ("#define KE %.1ff\n#define BW %.8ff\n#define TWO_WAY %.6ff\n#define LZ_MIN %.6ff\n"
               "#define HOLE_R %.3ff\n#define HOLE_DB0 %.2ff\n#define HOLE_DB1 %.2ff\n"
               "#define SUBAZ_SPACING %.3ff\n#define SUBAZ_MAX %d\n#define TVS_ALOFT %.3ff\n"
               "#define TC_FRAC %.3ff\n#define TC_CORE_X %.3ff\n#define TC_DECAY %.3ff\n"
               "#define NCH %d\n#define SL_MAX %d\n#define LZ_SIDELOBE %.4ff\n"
               "#define MELT_LAYER %.1ff\n#define WETGROW_DZ %.1ff\n#define RIME_DMAX %.1ff\n#define HAIL_NMIN %.3ef\n"
               "__constant__ float SUBOFF[5] = {%s};\n"
               % (KE_RE, math.radians(BEAMWIDTH), TWO_WAY, math.log(Z_FLOOR) + 0.01, HOLE_R, HOLE_DB[0], HOLE_DB[1],
                  SUBAZ_SPACING, SUBAZ_MAX, TVS_ALOFT, TC_FRAC, TC_CORE_X, TC_DECAY,
                  NCH, SL_MAX, math.log(10.0 ** (0.1 * SIDELOBE_MIN_DBZ)),
                  MELT_LAYER, WETGROW_DZ, RIME_DMAX, HAIL_NMIN,
                  ", ".join(f"{o:.3f}f" for o in SUB_OFFSETS)))
        src += "#define POL_ND0 %d\n" % pol.N_D0
        for name, key in (("RAIN", "rain"), ("SNOW", "snow"), ("RIME", "rime")):
            lo, hi = pol.D0_RANGE[key]
            st = pol.STATES[key]
            src += ("#define %s_NP %d\n#define %s_LO %.7ff\n#define %s_HI %.7ff\n__constant__ float %s_P[%d] = {%s};\n"
                    % (name, len(st), name, math.log(lo), name, math.log(hi), name, len(st),
                       ", ".join(f"{float(v):.6f}f" for v in st)))
        _MOD["m"] = cp.RawModule(code=src + _SRC, options=("--std=c++14", "--use_fast_math"))
    return _MOD["m"]


def _pol_tables():
    """The species' scattering tables on the device (polarimetry.table): rain, snow, rimed ice."""
    import cupy as cp
    if "pol" not in _MOD:
        from . import polarimetry as pol
        _MOD["pol"] = tuple(cp.asarray(pol.table(s).ravel(), dtype=cp.float32) for s in ("rain", "snow", "rime"))
    return _MOD["pol"]


def _launch(name, n, args, tpb=256):
    _module().get_function(name)(((int(n) + tpb - 1) // tpb,), (tpb,), args)


# ----------------------------------------------------------- patch fields
def _diag_number(q, rho, rho_x: float, n0):
    """Number per kg of an exponential size distribution with intercept n0 (m^-4)
    holding q (kg/kg) of particles of density rho_x: N = n0 / lambda."""
    import cupy as cp
    qq = cp.maximum(q, 1.0e-12)
    lam = (math.pi * rho_x * n0 / (rho * qq)) ** 0.25
    return cp.where(q > 1.0e-9, n0 / lam / rho, 0.0)


def radar_species(st, mp: int, T, rho):
    """(qr, nr, qs, ns, qg, ng) per kg for any ArWen microphysics scheme.  Hail
    joins graupel (the radar's rimed-ice class); number moments a scheme does
    not predict come from WSM / Lin-style fixed-intercept distributions."""
    import cupy as cp

    def get(*names):
        for n in names:
            a = getattr(st, n, None)
            if a is not None:
                return a
        return None

    zero = cp.zeros_like(T)
    qr, nr = get("qr"), get("nr", "qnr")
    qs, ns = get("qs"), get("ns", "qns")
    qg, ng = get("qg"), get("ng", "qng")
    qh, nh = get("qh"), get("nh", "qnh")
    if mp == 3 and qr is not None:                   # WSM3: precipitation is snow below freezing
        cold = T <= 273.15
        qs, ns = cp.where(cold, qr, 0.0), None
        qr = cp.where(cold, 0.0, qr)
    if get("qir") is not None:                       # P3: one ice category, split by rime fraction
        fr = cp.clip(st.qir / cp.maximum(st.qi, 1.0e-12), 0.0, 1.0)
        qs, ns, qg, ng = st.qi * (1.0 - fr), st.ni * (1.0 - fr), st.qi * fr, st.ni * fr
    if mp == 5 and qs is None and get("qi") is not None:   # Ferrier-Aligo: total ice + rime factor
        rimef = get("f_rimef")
        heavy = (rimef > 5.0) if rimef is not None else cp.zeros(T.shape, bool)
        qs, qg = cp.where(heavy, 0.0, st.qi), cp.where(heavy, st.qi, 0.0)
        ns = ng = None
    qr = zero if qr is None else qr
    if nr is None:
        nr = _diag_number(qr, rho, 1000.0, 8.0e6)
    if qs is None:
        qs, ns = zero, zero
    elif ns is None:
        n0s = cp.minimum(2.0e6 * cp.exp(0.12 * (273.15 - T)), 1.0e11)
        ns = _diag_number(qs, rho, 100.0, n0s)
    if qg is None:
        qg, ng = zero, zero
    elif ng is None:
        ng = _diag_number(qg, rho, 917.0, 4.0e4) if mp == 2 else _diag_number(qg, rho, 500.0, 4.0e6)
    if qh is not None:
        if nh is None:
            nh = _diag_number(qh, rho, 900.0, 4.0e4)
        qg, ng = qg + qh, ng + nh
    f32 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32)
    return tuple(f32(a) for a in (qr, nr, qs, ns, qg, ng))


# Graupel's echo (the user, 2026-11-19: "why is the dbz so high like why is there so much hail"): the line's cores
# peaked at 65-70 dBZ at 3.5-5.5 km under 20-35 m/s updrafts (run 20261119-192157), and the warnings' hail sizes come
# from that dBZ.  It is Thompson's graupel itself (4 g/kg of it reads 60-63 dBZ dry; WRF's melting term adds nothing
# here): cloud models carry too much large graupel aloft in convective cores and read 5-10 dB too high there (Varble
# et al. 2011, 2014).  PhysicsOptions.graupel_echo keeps that share of graupel's part of the echo, in linear Z:
# Z = Z_no_graupel + share x (Z - Z_no_graupel); rain, snow and cloud ice as the scheme reads them.  Display only: the
# storms are not changed.
GRAUPEL_ECHO_SCHEMES = (6, 8, 28)


class _NoGraupel:
    """The state with its graupel read as none (for the scheme's own reflectivity without it); everything else its."""
    def __init__(self, st):
        import cupy as cp
        self.__dict__["_st"] = st
        self.__dict__["qg"] = cp.zeros_like(st.qg)

    def __getattr__(self, name):
        return getattr(self.__dict__["_st"], name)


def graupel_echo(st, cfg, dbz, share: float):
    """``dbz`` (the scheme's own) with only ``share`` of graupel's part kept (GRAUPEL_ECHO_SCHEMES)."""
    import cupy as cp
    if getattr(st, "qg", None) is None:
        return dbz
    try:
        bare = _wrf_refl(_NoGraupel(st), cfg)
    except Exception:                                        # noqa: BLE001 -- a state that cannot: as it was
        bare = None
    if bare is None:
        return dbz
    zf = 10.0 ** (dbz / 10.0)
    zb = 10.0 ** (bare / 10.0)
    z = zb + np.float32(share) * cp.maximum(zf - zb, 0.0)
    out = 10.0 * cp.log10(cp.maximum(z, np.float32(1.0e-4)))
    return cp.ascontiguousarray(cp.where(dbz > bare, out, dbz), dtype=cp.float32)


def _wrf_refl(st, cfg):
    """gpuwm's REFL_10CM for the state's scheme (a copy: it lives in a reused scratch slot), or None
    for a scheme it has no between-steps operator for."""
    import cupy as cp
    try:
        from gpuwm.da.obsop import simulated_reflectivity
        return cp.ascontiguousarray(simulated_reflectivity(st, cfg), dtype=cp.float32).copy()
    except Exception:
        return None


def _temperature(st):
    """Temperature (K, float32) of a model state."""
    import cupy as cp
    thb = st.thb if st.thb.ndim == 3 else st.thb[:, None, None]
    pii = (st.p / 1.0e5) ** (287.0 / 1004.5)
    return ((thb + st.thp) * pii).astype(cp.float32)


def scheme_reflectivity(st, env, cfg, T):
    """The microphysics scheme's own 10-cm reflectivity (dBZ, nz x ny x nx), or None when it has none:
    ArWen's Morrison (WRF refl10cm_hm), else the scheme's WRF calc_refl10cm (Thompson with its graupel
    number, WSM6, WDM6, Milbrandt, P3, NSSL ...)."""
    import cupy as cp
    mp = int(env.physics.mp_physics)
    if mp == 10:
        from gpuwm.core.morrison import launch_refl10cm_wrf
        dbz = cp.empty(st.p.shape, dtype=cp.float32)
        launch_refl10cm_wrf(st.qv, st.qr, st.nr, st.qs, st.ns, st.qg, st.ng, T, st.p, dbz,
                            morr_rimed_ice=env.physics.morr_rimed_ice)
        rho = (st.p / (287.0 * T * (1.0 + 0.608 * st.qv))).astype(cp.float32)
        return wet_rimed_ice(dbz, st.qg, st.ng, T, rho, bool(env.physics.morr_rimed_ice))
    dbz = _wrf_refl(st, cfg)
    share = float(getattr(env.physics, "graupel_echo", 1.0))
    if dbz is not None and share < 1.0 and mp in GRAUPEL_ECHO_SCHEMES:
        dbz = graupel_echo(st, cfg, dbz, share)
    if mp == 9 and dbz is not None:
        # Milbrandt-Yau's ZET reads graupel and hail as dry ice until warmer than 0 C (fdielec), so a core
        # growing hail between 0 and -10 C -- wet growth, read like water by a real radar -- sat ~7 dB low
        # (the giant hail runs, 2026-11-18: 56-61 dBZ cores under 50-66 m/s updrafts, storms that looked
        # like they were dying).  The same wet share as Morrison's (wet_rimed_ice), above 0 C only
        rho = (st.p / (287.0 * T * (1.0 + 0.608 * st.qv))).astype(cp.float32)
        ngr = next((getattr(st, n_) for n_ in ("ng", "qng") if getattr(st, n_, None) is not None), None)
        nhl = next((getattr(st, n_) for n_ in ("nh", "qnh") if getattr(st, n_, None) is not None), None)
        if getattr(st, "qg", None) is not None and ngr is not None:
            dbz = wet_rimed_ice(dbz, st.qg, ngr, T, rho, False, below_melt_only=True)
        if getattr(st, "qh", None) is not None and nhl is not None:
            dbz = wet_rimed_ice(dbz, st.qh, nhl, T, rho, True, below_melt_only=True)
    if mp == 18 and dbz is not None:
        # NSSL's radardd02 floors at 0 dBZ, not -35 (gpuwm da/obsop._nssl_reflectivity): clear air read
        # as echo above the radars' floor, so the whole domain showed up as a square with noisy velocity
        dbz = cp.where(dbz <= 0.0, cp.float32(-35.0), dbz)
    return dbz


def model_reflectivity(patch):
    """A patch's reflectivity (dBZ) for the maps without the radars' fields: the scheme's own, or (a scheme
    without one) what PatchRadarFields derives."""
    st = patch.state
    dbz = scheme_reflectivity(st, patch.env, patch.cfg, _temperature(st))
    return dbz if dbz is not None else PatchRadarFields(patch).dbz


Z_FLOOR = 1.0e-4                  # mm6/m3 (-40 dBZ): the log fields' value where there is no echo

# Wet graupel and hail.  WRF's Morrison reflectivity (refl10cm_hm) sees rimed ice dry: ice's dielectric factor
# (|K|^2 0.176 against water's 0.93) at its own density, ~7 dB under a water drop of its size for hail and more for
# graupel.  A real core's 60-70 dBZ is wet hail -- melting below the freezing level, wet growth just above it --
# which scatters like water.  Rain alone tops out near 55 dBZ, so a run's cores sat on a flat ~52-55 dBZ plateau
# with nothing above.  WET_T: the rimed ice's wet share, 0 at WET_T[0], all of it from WET_T[1] (melting) on; it
# then reads as water drops of its size, the gain at most WET_GAIN_DB (a melting bright band's ~10 dB).  Exponential
# sizes (Morrison's graupel and hail), Rayleigh; DBZ_MAX caps what Rayleigh overstates for the largest hail at S band.
WET_T = (263.15, 273.15)
WET_GAIN_DB = 10.0
DBZ_MAX = 75.0


def wet_rimed_ice(dbz, qg, ng, T, rho, hail: bool, below_melt_only: bool = False):
    """``dbz`` (WRF's dry refl10cm) with the wet part of the rimed ice read as water (WET_T, WET_GAIN_DB).
    ``below_melt_only``: a scheme whose own reflectivity already reads it wet once warmer than 0 C (Milbrandt-Yau's
    fdielec): only the wet-growth layer, WET_T[0] .. 0 C, is added."""
    import cupy as cp
    rho_g = 900.0 if hail else 400.0                         # Morrison's hail / graupel bulk density
    q = cp.maximum(qg, 0.0) * rho                            # kg/m3
    n = cp.maximum(ng, 0.0) * rho                            # 1/m3
    has = (q > 1.0e-6) & (n > 1.0e-3)
    lam = cp.clip((math.pi * rho_g * cp.maximum(n, 1.0e-3) / cp.maximum(q, 1.0e-12)) ** (1.0 / 3.0), 500.0, 1.0e5)
    z_wet = 720.0 * n / lam ** 6 * 1.0e18                    # mm6/m3: drops of its sizes (D^6 moment)
    z_dry = 0.224 * (rho_g / 1000.0) ** 2 * z_wet             # as refl10cm sees it
    gain = min(10.0 ** (WET_GAIN_DB / 10.0), 1.0 / (0.224 * (rho_g / 1000.0) ** 2))
    wet = cp.clip((T - WET_T[0]) / (WET_T[1] - WET_T[0]), 0.0, 1.0)
    if below_melt_only:
        wet = cp.where(T > 273.15, 0.0, wet)
    add = cp.where(has, z_dry * (gain - 1.0) * wet, 0.0)
    z = 10.0 ** (dbz.astype(cp.float32) / 10.0) + add
    out = cp.where(add > 0.0, cp.minimum(10.0 * cp.log10(cp.maximum(z, 1.0e-6)), DBZ_MAX), dbz)
    return cp.ascontiguousarray(out, dtype=cp.float32)


def polarimetric_fields(dbz, T, rho, species, qc, w, h0, z_h, d0r=None) -> tuple:
    """radar_fields on one grid: (zh, zv, rz, kdp, vt, ahi, dh), each (nz, ny, nx) float32.  ``species``: (qr, nr, qs,
    ns, qg, ng) per kg; ``dbz``: the scheme's reflectivity or None; ``qc``: cloud water or None; ``w``: vertical wind
    at the cells; ``h0``: each column's 0 C height; ``d0r``: rain_size_sorting's (D0, levels) or None."""
    import cupy as cp
    nz, ny, nx = T.shape
    f32 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32)      # noqa: E731
    out = tuple(cp.empty((nz, ny, nx), cp.float32) for _ in range(7))
    n = nz * ny * nx
    _launch("radar_fields", n, (f32(dbz) if dbz is not None else np.intp(0), f32(T), f32(rho), *(f32(a) for a in species),
                                f32(qc) if qc is not None else np.intp(0), f32(w), f32(h0), f32(z_h),
                                d0r[0] if d0r is not None else np.intp(0), np.int32(d0r[1] if d0r else 0),
                                np.int32(nx), np.int32(ny), *_pol_tables(), *out, np.int64(n)))
    return out


class PatchRadarFields:
    """Radar-ready fields of one patch at one moment (linear Z etc., and their logs for sample_sweep).

    A run builds them in two steps (build_fields): the echo and the circulations of every patch, then,
    once the tornadoes have been followed from the last refresh (TornadoTracker), their winds and
    debris (finish).  Built alone (tests, map products) a patch finishes at once, each tornado's
    debris fully grown.  ``refine``: join hooks to their tips and sharpen the echo (connect_hooks,
    sharpen_echo)."""

    def __init__(self, patch, finish: bool = True, refine: bool = False, slim_hook: float = 0.0,
                 hook_style: str = "slim", hook_len: float = 0.0, hook_growth=None):
        import cupy as cp

        st, env = patch.state, patch.env
        mp = int(env.physics.mp_physics)
        nz, ny, nx = st.p.shape
        self.patch_id = patch.id
        self.x0, self.y0 = patch.world_x0(), patch.world_y0()
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx = env.grid.dx
        T = _temperature(st)
        rho = (st.p / (287.0 * T * (1.0 + 0.608 * st.qv))).astype(cp.float32)
        dbz = scheme_reflectivity(st, env, patch.cfg, T)
        if mp == 10:
            species = (st.qr, st.nr, st.qs, st.ns, st.qg, st.ng)
        else:
            # the scheme's reflectivity sets the magnitude; these species' mass and number set ZDR, rho_hv, KDP
            species = radar_species(st, mp, T, rho)
        # a scheme with its own hail (Milbrandt-Yau, NSSL): the largest stone at the ground per column (hail.py)
        qh = getattr(st, "qh", None)
        nh = next((getattr(st, n_) for n_ in ("nh", "qnh") if getattr(st, n_, None) is not None), None)
        self.hail_d = None
        if qh is not None and nh is not None:
            from .hail import scheme_dmax
            self.hail_d = scheme_dmax(qh, nh, rho, env.z_h, cp)
        mx, my = env.motion                          # ground-relative winds on a moving grid
        self.uc = cp.ascontiguousarray(0.5 * (st.u[:, :, :-1] + st.u[:, :, 1:]) + mx)
        self.vc = cp.ascontiguousarray(0.5 * (st.v[:, :-1, :] + st.v[:, 1:, :]) + my)
        self.wc = cp.ascontiguousarray(0.5 * (st.w[:-1] + st.w[1:]))
        tke = getattr(st, "tke", None)
        self.tke = cp.ascontiguousarray(tke[:nz]) if tke is not None and tke.shape[0] >= nz else None
        self.z_h = env.column_device("z_h") if hasattr(env, "column_device") else cp.asarray(
            env.z_h, dtype=cp.float32)
        self.ztop = float(env.z_w[-1])
        h0 = freezing_height(T, self.z_h)
        # the rain's sizes sorted by the storm-relative winds on the way down (the ZDR arc): storm-scale grids only
        d0r = rain_size_sorting(self, env, species[0], species[1], rho, h0) if self.dx >= FEATURE_MIN_DX else None
        # zh, zv, rz, kdp, vt, and ahi (hail's attenuation index) and dh (the largest stones, mm: the TBSS's hail)
        (self.zh, self.zv, self.rz, self.kdp, self.vt, self.ahi, self.dh) = polarimetric_fields(
            dbz, T, rho, species, getattr(st, "qc", None), self.wc, h0, self.z_h, d0r)
        del d0r
        if dbz is None:
            dbz = cp.where(self.zh > 1.0e-3, 10.0 * cp.log10(cp.maximum(self.zh, 1.0e-3)), -35.0).astype(cp.float32)
        self.dbz = dbz
        # over terrain: each column's ground (m above the model's zero), its levels squeezed over it (sample_sweep)
        self.hgt = (cp.ascontiguousarray(st.ht, dtype=cp.float32)
                    if getattr(env, "terrain", None) is not None else None)
        self.tornadoes = None                    # (n, 7) float32: sub-grid tornadoes (add_debris)
        self.tornado_winds = None                # (n, levels, radii): the model's tangential wind about them
        self.clouds = []                         # the tornadoes whose winds and debris finish() adds
        self.debris = []                         # the tornadoes' debris (DebrisGrid), which sample_sweep adds to the echo
        self.lzh = self.lzv = self.lrz = None    # logs of zh, zv, rz (finish)
        # the circulations: tornadoes, and the low-level rotation a hook wraps around.  Storm-scale features (km
        # across) only on grids of FEATURE_MIN_DX and coarser: on a ~10 / ~1 m zoom level their windows ran to
        # thousands of cells (33 s of every refresh at 1.2 m), on a box smaller than the features; the coarser
        # levels around it carry them
        self.thp0 = st.thp[0]                    # the lowest level's theta': is there RFD / outflow air
        self.cyc = float(getattr(env, "cyc", 1.0))       # +1 north, -1 south: which way a mesocyclone / tornado turns
        if self.dx >= FEATURE_MIN_DX:
            self.vrot = lowlevel_vrot(self.uc, self.vc, env.z_h, self.dx, self.cyc)
            add_fine_lines(self, env, (patch.id * 7919 + int(getattr(env, "clock", 0.0))) & 0x7FFFFFFF)
            add_v_notch(self, env)
        else:
            self.vrot = None
        self.found = find_tornadoes(self, env)
        if refine:
            connect_hooks(self, env)
            sharpen_echo(self)
        if slim_hook > 0.0:
            slim_hooks(self, env, slim_hook, hook_style, hook_len, hook_growth)
        if finish:
            self.finish(env, [Tornado.grown(d) for d in self.found])

    def finish(self, env, tornadoes) -> None:
        """The tornadoes' winds and debris (``tornadoes``: TornadoTracker's, or Tornado.grown), then the
        log fields sample_sweep interpolates."""
        import cupy as cp
        self.clouds = snap_debris(self, env, list(tornadoes))
        self.tornadoes = self.tornado_winds = None
        add_debris(self, env)
        self.lzh = cp.log(cp.maximum(self.zh, Z_FLOOR))
        self.lzv = cp.log(cp.maximum(self.zv, Z_FLOOR))
        self.lrz = cp.log(cp.maximum(self.rz, Z_FLOOR))
        self.zh = self.zv = self.rz = None          # sampling reads only their logs (and dbz) from here on
        self.vrot = None

def build_fields(patches, env, tracker=None, refine: bool = False, nests=(), holes=(),
                 slim_hook: float = 0.0, hook_style: str = "slim", hook_len: float = 0.0,
                 hook_growth: "HookGrowth | None" = None) -> dict:
    """Every patch's radar fields at one moment of a run ({patch id: PatchRadarFields}): the echo and
    the circulations, then the tornadoes followed by ``tracker`` (their debris grown or fallen out
    since its last refresh) with their winds and debris.  ``nests``: refinement nests' patches (every level,
    each with its ``nest_level``), sampled instead of the coarser grids inside ``holes`` (ground x0, y0, x1, y1,
    level, id, d0, ramp each: nest.Nests.holes): the finest grid at a point is seen, crossfaded from the
    coarser one just inside each nest (_crossfade), so no seam shows at its edge."""
    level = {p.id: 0 for p in patches}
    level.update({p.id: int(getattr(p, "nest_level", 1)) for p in nests})
    if hook_growth is not None and slim_hook > 0.0:
        hook_growth.begin(float(getattr(env, "clock", 0.0)))
    fields = {p.id: PatchRadarFields(p, finish=False, refine=refine, slim_hook=slim_hook, hook_style=hook_style,
                                     hook_len=hook_len, hook_growth=hook_growth)
              for p in list(patches) + list(nests)}
    if hook_growth is not None and slim_hook > 0.0:
        hook_growth.end()
    for pid, f in fields.items():
        over = [h for h in holes if h[4] > level[pid]]
        f.found = [d for d in f.found if not _in_holes(d["x"], d["y"], over)]
    found = _merge_tornadoes([d for f in fields.values() for d in f.found])
    tors = (tracker.update(float(getattr(env, "clock", 0.0)), found) if tracker is not None
            else [Tornado.grown(d) for d in found])
    for pid, f in fields.items():
        f.finish(env, tors)
        _crossfade(f, [h for h in holes if h[4] > level[pid]], next((h for h in holes if h[5] == pid), None))
    return fields


def _in_holes(x: float, y: float, holes) -> bool:
    return any(h[0] <= x < h[2] and h[1] <= y < h[3] for h in holes)


def _hole_weight(f: "PatchRadarFields", hole):
    """0..1 on the field's columns: how much the nest of ``hole`` takes over there (0 outside it and in its
    boundary zone, 1 from d0 + ramp inside its edge), or None where the field and the nest do not meet."""
    import cupy as cp
    x0, y0, x1, y1, _, _, d0, ramp = hole
    if x1 <= f.x0 or x0 >= f.x0 + f.nx * f.dx or y1 <= f.y0 or y0 >= f.y0 + f.ny * f.dx:
        return None
    X = f.x0 + (cp.arange(f.nx, dtype=cp.float32) + 0.5) * f.dx
    Y = f.y0 + (cp.arange(f.ny, dtype=cp.float32) + 0.5) * f.dx
    dx_in = cp.minimum(X - x0, x1 - X)[None, :]
    dy_in = cp.minimum(Y - y0, y1 - Y)[:, None]
    d = cp.minimum(dx_in, dy_in)                     # m inside the nest's edge (negative outside)
    return cp.clip((d - d0) / ramp, 0.0, 1.0)


def _crossfade(f: "PatchRadarFields", over, own) -> None:
    """Each grid's share of the echo where nests overlap it: a coarser grid fades out across a ramp just inside
    each finer nest (``over``) as that nest (``own``, for a nest's own field) fades in, so the shares add to 1
    and reflectivity, velocity and dual-pol run on across the edge.  A hard cut left a low-echo line there:
    the sampler interpolates log Z, and the masked cells pulled the coarse grid's values down for a cell
    outside the nest.  Applied as log(weight) on the log fields (Z, Zv and rho's Z scale with it) and to KDP."""
    import cupy as cp
    w = None
    for h in over:
        a = _hole_weight(f, h)
        if a is not None:
            w = (1.0 - a) if w is None else w * (1.0 - a)
    if own is not None:
        a = _hole_weight(f, own)
        if a is not None:
            w = a if w is None else w * a
    for d in f.debris:                               # its debris, on its own grid: the same shares
        for h, sign in [(h, -1.0) for h in over] + ([(own, 1.0)] if own is not None else []):
            a = _hole_weight(d, h)
            if a is not None:
                d.a[..., 0] *= (a if sign > 0.0 else 1.0 - a)[None]
            elif sign > 0.0:
                d.a[..., 0] = 0.0
    if w is None:
        return
    floor = math.log(Z_FLOOR)
    lw = cp.where(w > 1.0e-6, cp.log(cp.maximum(w, 1.0e-6)), -1.0e30).astype(cp.float32)[None]
    for a in (f.lzh, f.lzv, f.lrz):
        a[...] = cp.maximum(a + lw, floor)
    f.kdp *= w.astype(f.kdp.dtype)[None]
    if getattr(f, "ahi", None) is not None:
        f.ahi *= w.astype(f.ahi.dtype)[None]


# Outflow boundaries as a radar sees them: a faint, noisy fine line (FINE_DBZ) along a cold pool's
# leading edge, where the low-level convergence piles up insects and turbulent (Bragg-scattering) air --
# the gust fronts that run out ahead of storms on real low-level scans.  Where the air ~250 m up converges
# (FINE_CONV) across a sharp surface theta' gradient (FINE_GRAD), in the lowest ~1.5 km, with insects'
# dual-pol (ZDR ~3 dB, CC ~0.6); grainy along the line, so it reads as a broken line, not a stripe.
# Subtle and close in only: a shallow line that a radar's low beam catches within ~20 km and loses by
# FINE_RANGE[1] (the beam rising over the layer and the sensitivity falling off with range), one cell wide
# (the ridge of the convergence), and only where a strong cold pool (FINE_COLD) pushes hard into the
# inflow: ordinary outflow edges show nothing.
FINE_CONV = (2.0e-3, 5.0e-3)     # 1/s of convergence: none .. full
FINE_GRAD = (0.3, 0.8)           # K/km of surface theta' gradient: none .. full (a 1 km grid smears a gust
                                 # front to ~0.3-0.5 K/km, so only the sharpest show)
FINE_COLD = (3.0, 6.0)           # K: the cold pool's theta' deficit within ~3 km behind the edge: none .. full
FINE_DBZ = (8.0, 25.0)           # dBZ: faintest .. strongest (capped at 25)
FINE_TOP = (700.0, 1200.0)       # m: full below, none above
FINE_RANGE = (20000.0, 45000.0)  # m from the nearest radar: full within, gone beyond


def add_fine_lines(f: "PatchRadarFields", env, seed: int) -> None:
    """The outflow boundaries' fine lines in the patch's Zh, Zv and rho_hv (in place)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    dx = f.dx
    zh_host = np.asarray(env.z_h)
    kz = min(int(np.searchsorted(zh_host, 250.0)), f.nz - 1)
    u, v = f.uc[kz], f.vc[kz]
    conv = -(cp.gradient(u, dx, axis=1) + cp.gradient(v, dx, axis=0))
    T = f.thp0.astype(cp.float32)
    gy, gx = cp.gradient(T, dx)
    grad = cp.hypot(gx, gy) * 1000.0                                      # K/km
    a = cp.clip((conv - FINE_CONV[0]) / (FINE_CONV[1] - FINE_CONV[0]), 0.0, 1.0)
    b = cp.clip((grad - FINE_GRAD[0]) / (FINE_GRAD[1] - FINE_GRAD[0]), 0.0, 1.0)
    # on the warm side of the edge: the cold air itself is not the line
    behind = ndimage.minimum_filter(T, size=7)
    warm = cp.clip((T - behind - 0.3) / 1.0, 0.0, 1.0)
    cold = cp.clip((-behind - FINE_COLD[0]) / (FINE_COLD[1] - FINE_COLD[0]), 0.0, 1.0)
    line = a * b * cold * (0.4 + 0.6 * warm)
    if float(line.max()) < 0.05:
        return
    # thin: only the ridge across the line, one cell wide
    line = cp.where(line >= 0.9 * ndimage.maximum_filter(line, size=3), line, 0.0)
    sites = getattr(env, "radar_xy", None)                                # the run's radars (sim)
    if sites:
        ny, nx = line.shape
        X = f.x0 + (cp.arange(nx, dtype=cp.float32) + 0.5) * dx
        Y = f.y0 + (cp.arange(ny, dtype=cp.float32) + 0.5) * dx
        d = cp.full(line.shape, cp.inf, dtype=cp.float32)
        for sx, sy in sites:
            d = cp.minimum(d, cp.hypot(X[None, :] - sx, Y[:, None] - sy))
        line = line * cp.clip((FINE_RANGE[1] - d) / (FINE_RANGE[1] - FINE_RANGE[0]), 0.0, 1.0)
        if float(line.max()) < 0.05:
            return
    rs = cp.random.RandomState(seed)
    grain = 0.45 + 0.9 * rs.random_sample(line.shape, dtype=cp.float32)          # a broken, noisy line
    s = cp.clip(line * grain, 0.0, 1.0)
    z = cp.where(s > 0.08, 10.0 ** (0.1 * (FINE_DBZ[0] + (FINE_DBZ[1] - FINE_DBZ[0]) * s)), 0.0)
    kt = min(int(np.searchsorted(zh_host, FINE_TOP[1])) + 1, f.nz)
    wz = cp.asarray(np.clip((FINE_TOP[1] - zh_host[:kt]) / (FINE_TOP[1] - FINE_TOP[0]), 0.0, 1.0), cp.float32)
    add = (z[None] * wz[:, None, None]).astype(cp.float32)
    f.zh[:kt] += add
    f.zv[:kt] += add / 2.0                                                # ZDR ~3 dB, as insects give
    f.rz[:kt] += 0.6 * add / math.sqrt(2.0)


def freezing_height(T, z_h):
    """Each column's 0 C height (m, on the flat levels z_h): where the temperature first falls below freezing going
    up, interpolated between the levels; the lowest level's height where it is below freezing at the ground."""
    import cupy as cp
    z = cp.asarray(z_h, dtype=cp.float32)
    cold = T < 273.15
    k1 = cp.argmax(cold, axis=0)                                  # the first level below freezing (0: none or all)
    none = ~cold.any(axis=0)
    k1 = cp.where(none, T.shape[0] - 1, k1)
    k0 = cp.maximum(k1 - 1, 0)
    t0 = cp.take_along_axis(T, k0[None], axis=0)[0]
    t1 = cp.take_along_axis(T, k1[None], axis=0)[0]
    f = cp.clip((t0 - 273.15) / cp.maximum(t0 - t1, 1.0e-3), 0.0, 1.0)
    h = z[k0] + f * (z[k1] - z[k0])
    h = cp.where(k1 == 0, z[0], h)
    return cp.ascontiguousarray(cp.where(none, z[-1], h), dtype=cp.float32)


# The ZDR arc (Kumjian & Ryzhkov 2008, 2009; Dawson et al. 2015) from size sorting.  Rain leaves the melting level
# with one spread of sizes and falls through the storm-relative wind: a drop of fall speed v drifts U dz / v through
# each layer, so the big, fast drops land near where they formed and the small ones far downwind.  Where the low-level
# storm-relative inflow is strong (the strongly sheared, high-helicity environments of supercells) the inflow edge
# of the forward flank keeps only the big drops: ZDR 3-5 dB in modest echo, with small drops piled up deeper in.  The
# rain at each level below SORT_TOP is the source level's rain (the scheme's mass and number there, gamma mu = 2,
# SORT_BINS sizes) gathered from where each size started (map_coordinates on the storm-relative drift through the
# levels above, mode "nearest" so a nest's edge carries its neighbours' rain), and its D0 replaces the scheme's own in
# the share of the local rain the sorted rain accounts for (the rest formed lower down).  Steady state in the storm's
# frame; no evaporation, breakup or collisions on the way down.
SORT_TOP = (1500.0, 3500.0)       # m: the source level, the 0 C height clipped to these
SORT_BINS = np.geomspace(0.3, 7.0, 12)   # mm


def rain_size_sorting(f: "PatchRadarFields", env, qr, nr, rho, h0):
    """(D0 (mm) of the size-sorted rain on the lowest levels, 0 where there is none, that many levels), or None."""
    import cupy as cp
    from cupyx.scipy import ndimage
    zh = np.asarray(env.z_h, dtype=np.float64)
    top = float(np.clip(float(cp.median(h0)), *SORT_TOP))
    ks = int(np.searchsorted(zh, top))
    if ks < 2 or ks >= len(zh):
        return None
    W = rho[ks] * qr[ks]                                           # kg/m3 of rain at the source level
    if float(W.max()) < 1.0e-5:
        return None
    Nt = rho[ks] * nr[ks]

    def gamma(W_, Nt_):                                            # slope (1/mm) and D0 (mm) of the mu = 2 gamma
        lam = cp.cbrt(10.0 * math.pi * 1000.0 * cp.maximum(Nt_, 1.0) / cp.maximum(W_, 1.0e-12)) / 1000.0
        d0 = cp.clip(5.67 / lam, 0.15, 5.0)
        return 5.67 / d0, d0

    lam, _ = gamma(W, Nt)
    edges = np.sqrt(SORT_BINS[1:] * SORT_BINS[:-1])
    edges = np.concatenate(([SORT_BINS[0] ** 2 / edges[0]], edges, [SORT_BINS[-1] ** 2 / edges[-1]]))
    D = cp.asarray(SORT_BINS, cp.float32)[:, None, None]
    dD = cp.asarray(np.diff(edges), cp.float32)[:, None, None]
    # drops per m3 in each size at the source: N0 D^2 exp(-lam D) dD, the mass the scheme's (pi/6 rho_w Gamma(6) N0 /
    # lam^6 = W)
    N0 = W * 1000.0 * lam ** 6 / 0.0628319
    src = cp.where(W[None] > 1.0e-7, N0[None] * D * D * cp.exp(-lam[None] * D) * dD, 0.0).astype(cp.float32)
    vb = SORT_BINS
    vfall = -0.1021 + 4.932 * vb - 0.9551 * vb ** 2 + 0.07934 * vb ** 3 - 0.002362 * vb ** 4   # Brandes et al. 2002
    vfall = cp.asarray(np.maximum(vfall, 0.3), cp.float32)[:, None, None]
    cx, cy = env.storm_motion
    ny, nx = W.shape
    jj, ii = cp.meshgrid(cp.arange(ny, dtype=cp.float32), cp.arange(nx, dtype=cp.float32), indexing="ij")
    bb = cp.broadcast_to(cp.arange(len(SORT_BINS), dtype=cp.float32)[:, None, None], src.shape)
    ex = cp.zeros(src.shape, cp.float32)                          # m each size has drifted east, north
    ey = cp.zeros(src.shape, cp.float32)
    out = cp.zeros((ks, ny, nx), cp.float32)
    for k in range(ks - 1, -1, -1):
        dz = float(zh[k + 1] - zh[k])
        u = 0.5 * (f.uc[k] + f.uc[k + 1]) - cx
        v = 0.5 * (f.vc[k] + f.vc[k + 1]) - cy
        v_t = vfall * ((1.2 / cp.maximum(0.5 * (rho[k] + rho[k + 1]), 0.3)) ** 0.4)[None]
        ex += u[None] * dz / v_t
        ey += v[None] * dz / v_t
        got = ndimage.map_coordinates(src, cp.stack([bb, jj[None] - ey / f.dx, ii[None] - ex / f.dx]),
                                      order=1, mode="nearest")
        m3 = (got * D ** 3).sum(axis=0)
        m4 = (got * D ** 4).sum(axis=0)
        d0s = cp.clip(0.945 * m4 / cp.maximum(m3, 1.0e-12), 0.15, 5.5)     # D0 = 0.945 Dm for mu = 2
        Wk = rho[k] * qr[k]
        share = cp.clip(math.pi / 6.0 * 1.0e-6 * m3 / cp.maximum(Wk, 1.0e-12), 0.0, 1.0)  # kg/m3 sorted / local
        _, d0l = gamma(Wk, rho[k] * nr[k])
        d0 = cp.exp(share * cp.log(d0s) + (1.0 - share) * cp.log(d0l))
        out[k] = cp.where((Wk > 1.0e-7) & (m3 > 0.0), d0, 0.0)
    return cp.ascontiguousarray(out), ks


# The V-notch (Lemon et al. 1978; Browning & Donaldson 1963): the strong upper-level storm-relative flow parts
# round a strong supercell's updraft like a stream round a rock, so the forward flank's echo aloft splits into two
# lobes with a weaker channel down the middle, opening downstream from just past the core.  The grid's anvil-level
# flow smears it out, so it is drawn in above VNOTCH_BASE for updrafts past VNOTCH_W: the echo along the axis of
# the 6-10 km storm-relative wind weakened by up to VNOTCH_DB, the channel widening downstream (VNOTCH_ANGLE).
VNOTCH_W = (18.0, 35.0)       # m/s of updraft at ~5 km: none .. full
VNOTCH_BASE = (1500.0, 3500.0)   # m: none below, full above
VNOTCH_DB = 22.0              # dB taken off the channel's axis at full strength
VNOTCH_ANGLE = 18.0           # deg: the channel's half-angle
VNOTCH_LEN = (2500.0, 40000.0)   # m downstream of the updraft: where it starts .. fades out
VNOTCH_MAX = 4


def add_v_notch(f: "PatchRadarFields", env) -> None:
    """Each strong supercell's V-notch in the patch's Zh, Zv and rho_hv (in place, all scaled alike)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    dx = f.dx
    zh_host = np.asarray(env.z_h)
    k5 = min(int(np.searchsorted(zh_host, 5000.0)), f.nz - 1)
    w5 = ndimage.maximum_filter(f.wc[k5], size=max(3, int(round(6000.0 / dx)) | 1))
    s = cp.clip((w5 - VNOTCH_W[0]) / (VNOTCH_W[1] - VNOTCH_W[0]), 0.0, 1.0)
    peak = (s > 0.05) & (f.wc[k5] >= w5)
    if not bool(peak.any()):
        return
    jj, ii = cp.nonzero(peak)
    order = cp.argsort(-f.wc[k5][jj, ii])[:VNOTCH_MAX]
    cx, cy = env.storm_motion
    hi = (zh_host >= 6000.0) & (zh_host <= 10000.0)
    if not hi.any():
        return
    u, v = float(np.mean(env.u_ground[hi])) - cx, float(np.mean(env.v_ground[hi])) - cy
    sp = math.hypot(u, v)
    if sp < 8.0:                                    # weak anvil-level flow: no obstacle flow to part
        return
    ux, uy = u / sp, v / sp
    X = (cp.arange(f.nx, dtype=cp.float32) + 0.5) * dx
    Y = (cp.arange(f.ny, dtype=cp.float32) + 0.5) * dx
    cut = cp.zeros((f.ny, f.nx), cp.float32)
    tan = math.tan(math.radians(VNOTCH_ANGLE))
    for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
        st = float(s[j, i]) * min(1.0, sp / 20.0)
        ex, ey = X[None, :] - (i + 0.5) * dx, Y[:, None] - (j + 0.5) * dx
        along = ex * ux + ey * uy
        cross = -ex * uy + ey * ux
        half = 800.0 + tan * cp.maximum(along, 0.0)
        a0, a1 = VNOTCH_LEN
        on = cp.clip((along - a0) / 3000.0, 0.0, 1.0) * cp.clip((a1 - along) / (0.4 * a1), 0.0, 1.0)
        cut = cp.maximum(cut, st * on * cp.exp(-0.5 * (cross / half) ** 2))
    if float(cut.max()) < 0.05:
        return
    cut = ndimage.gaussian_filter(cut, sigma=max(1.0, 700.0 / dx))
    k0 = int(np.searchsorted(zh_host, VNOTCH_BASE[0]))
    if k0 >= f.nz:
        return
    wz = cp.asarray(np.clip((zh_host[k0:f.nz] - VNOTCH_BASE[0]) / (VNOTCH_BASE[1] - VNOTCH_BASE[0]), 0.0, 1.0),
                    cp.float32)
    fac = (10.0 ** (-0.1 * VNOTCH_DB * cut))[None] ** wz[:, None, None]
    f.zh[k0:] *= fac
    f.zv[k0:] *= fac
    f.rz[k0:] *= fac


# Tornado debris (the TDS, the debris ball).  Where the lowest model level holds a tornado, lofted
# debris joins the beam as one more scatterer: reflective, tumbling (ZDR ~0, scattered) and badly
# decorrelated (rho_hv 0.2-0.8; Ryzhkov et al. 2005, Bodine et al. 2013).  A tornado is either a
# vortex the grid resolves (a tight core of strong vorticity and wind), or one below the grid's reach
# under a TVS-like circulation: the mean vorticity within a circle gives the rotational velocity a
# radar would measure (Vrot = zeta R / 2, the strongest for circles up to TVS_RADIUS and in the
# lowest km, where a 0.5-degree beam looks), and under a low-level updraft that is stretching it,
# there is a tornado from TVS_VROT up, of DEBRIS_V0 + TVS_GAIN x (Vrot - TVS_VROT) (Vrot 14 m/s -> 35 m/s,
# EF0-1; 20 -> 46, EF1; 25 -> 55, EF2; 30 -> 64, EF3; 40 -> 82, EF4; after Smith et al. 2015).  A 0.5-1 km
# grid smooths a mesocyclone's low-level spin (the logged Vrot of a 4600 J/kg, 70 kt supercell at 500 m
# peaked near 20 m/s), so the threshold sits below the ~20 m/s of observed tornadic couplets.  The radar sees its winds in place of the model's smeared vortex (sample_cut,
# add_tornado_wind) and the debris it lofts.
# How much debris depends on that wind and on what is under it: the land cover (landcover.py: forests
# the most, then built-up land, farm-and-woodland, crops and grass, water next to nothing) and the
# towns of the population data on top.  Observed TDSs reach 45-60 dBZ, debris balls of violent
# tornadoes 65-70 (Bodine et al. 2013; Van Den Broeke & Jauernic 2014); the beam's CC only drops
# where the debris echo rivals the rain's (the mixture rho_hv of sample_cut), which it now does in
# most hooks (it used to top out at 35-60 dBZ and vanish in a 55-60 dBZ hook).
DEBRIS_V0 = 35.0              # m/s at the lowest level: lofting starts (about EF1)
DEBRIS_V1 = 80.0              # m/s: full strength (violent)
DEBRIS_STRONG = 50.0          # m/s: only strong tornadoes (EF2+, ~110 mph) show a debris ball
DEBRIS_MAX_R = 1200.0         # m: the ball's (and its CC drop's) mean radius, at most: 1.5 mi across ...
DEBRIS_REACH = 2200.0         # m: ... and the farthest a lobe of it gets
DEBRIS_R = (330.0, 270.0)     # m: its plateau's mean radius, barely strong .. + this for a violent tornado
DEBRIS_EDGE = (190.0, 110.0)  # m: ... and its edge's falloff (Gaussian) past that
DEBRIS_ZETA_500M = 0.08       # 1/s at a 500 m grid, scaled with it: a resolved vortex's tight core
DEBRIS_RHO = (0.15, 0.85)        # rho_hv of the debris alone: Mie-sized pieces .. small ones (observed TDSs 0.2-0.7,
                                 # Ryzhkov et al. 2005; Bodine et al. 2014); ~0.5 for light loads, ~0.2 the heaviest
DEBRIS_SIZE = (0.06, 0.25)       # m: the biggest pieces near the ground, the lightest .. the heaviest load
DEBRIS_SIZE_TOP = 0.01           # m: what is lofted highest (leaves, insulation)
DEBRIS_SIZE_H = 1500.0           # m: the big pieces' e-folding height
DEBRIS_MIE_X = 3.0               # the size parameter (pi D / lambda) by which a piece decorrelates
DEBRIS_CLEAR = (0.75, 0.2, 0.6)  # the share of the core's rain echo the debris takes over: 75% for the
                                 # weakest, 95% from strength 0.6 (EF3) up, as the ball builds up (g): enough that
                                 # even an EF0-1's CC drop shows as a solid patch, not speckle
TVS_RADIUS = 1500.0           # m (2.5 cells at least): the circle Vrot is measured over
FEATURE_MIN_DX = 25.0         # m: finer grids (a ~10 / ~1 m zoom's) skip the storm-scale radar features
FEATURE_CELLS = 100           # the most cells a tornado search window reaches out (a 1 km window at 1.2 m: 833)
TVS_VROT = 14.0               # m/s (27 kt of model Vrot): the weakest circulation that makes a tornado
TVS_GAIN = 1.8                # the tornado's peak wind per m/s of Vrot
TVS_WIND_MAX = 90.0           # m/s: the wind the debris ball is full at (and the "stronger tornadoes" cap's least)
# The most a sub-grid tornado's peak wind can be (the user, 2026-11-15: "a higher ceiling for EF5s like up to
# 300 mph").  It was TVS_WIND_MAX, 90 m/s: 201 mph, the bottom of EF5, so every EF5 read the same and a help's
# "stronger tornado" had nowhere to go.  135 m/s (302 mph) is the strongest wind a mobile Doppler has measured in a
# tornado (Bridge Creek-Moore 1999, El Reno 2013: 135-140 m/s).  The wind per m/s of Vrot is as it was, so it takes
# a far stronger circulation to get there: Vrot 45 m/s for 90, 58 for 115 (257 mph), 70 for 135 at TVS_GAIN.
TVS_WIND_CEIL = 135.0         # m/s
TVS_UPDRAFT = 4.0             # m/s at ~1 km within TVS_RADIUS: the circulation is being stretched
# Only mature storms make tornadoes.  A storm that has just fired has strong low-level rotation too --
# the environment's helicity tilted up by its first updraft, and the storm start's own push stretching
# it -- but no rear-flank downdraft yet, and real tornadoes come late in a supercell's life, out of the
# RFD's outflow wrapped round the low-level mesocyclone.  A circulation is a tornado only with
# outflow air (theta' TORNADO_COLD or colder) within TORNADO_COLD_KM of it and, in a run, under a storm
# whose deep updraft has been followed for TORNADO_MIN_AGE and that no storm-start push is still
# forcing (env.tornado_ok, set by the simulation); and TornadoTracker gives it winds and debris only
# once it has been found for TORNADO_CONFIRM, so a one-refresh spin-up never drops one.
# A strong circulation needs less: the RFDs of strongly tornadic supercells are often only slightly cold
# (Markowski et al. 2002: theta deficits of ~1 K or less), and a strong storm's RFD here read -0.6 to -0.8 K
# under Vrot 23-28 m/s, so the gate turned the run's strongest tornado away for an hour and split the rest
# into 1-3 min pieces as the coldest air within 5 km crossed -1 K from refresh to refresh.  A tornado
# already followed (env.tornado_near) keeps its outflow test passed while it is found again.
TORNADO_COLD = -1.0           # K
TORNADO_COLD_KM = 5.0
TORNADO_COLD_STRONG = -0.3    # K: enough for a circulation of TORNADO_STRONG_VROT or more
TORNADO_STRONG_VROT = 20.0    # m/s of model Vrot (39 kt)
TORNADO_COLD = -1.0           # K
TORNADO_COLD_KM = 5.0
TORNADO_MIN_AGE = 1500.0      # s
TORNADO_CONFIRM = 120.0       # s
# On a grid that resolves the tornado itself (VORTEX_DX or finer: the nests, the tornado zoom, a sub-200 m run) a
# tornado is the vortex's own strength (find_vortex_tornadoes), not the storm-scale gates above: the updraft
# tracker's age (TORNADO_MIN_AGE) and the outflow test kept turning real, resolved tornadoes away -- or split them
# -- whenever the storm's tracking re-linked its updrafts (the user, 2026-11-10: "unreliable mesocyclone
# tracking").  A vortex there is a tornado when, at the lowest level, its azimuthal-mean tangential wind reaches
# VORTEX_VT (it turns: no straight-line RFD gust passes) at a radius of at most VORTEX_RMAX (tornado-scale, not the
# mesocyclone), and its strongest ground-relative wind within VORTEX_REACH_X of that radius reaches EF0 (EF_WIND[0]).
# Only storm-start and nudger pushes and hurricane eyewalls still rule one out (Simulation._tornado_ok(forced_only)).
VORTEX_DX = 200.0             # m: grids this fine or finer
VORTEX_ZETA = 0.03            # 1/s at the lowest level: a candidate's core
VORTEX_VT = 18.0              # m/s of azimuthal-mean tangential wind (grids of 100 m or finer) ...
VORTEX_VT_COARSE = 12.0       # ... easing to this at VORTEX_DX: a 200 m grid smooths a tornado's core over two or three
                              # cells, its tangential wind reads ~zeta r / 2 (a 0.14/s vortex with 33 m/s ground winds
                              # read 14 m/s at 200 m and was missed, test run 2026-11-10)
VORTEX_RMAX = 1000.0          # m
VORTEX_REACH_X = 2.0          # x the radius of the peak tangential wind


# Estimated strength along a tornado's track (Simulation.tornado_tracks: the map's colours, the tornado list and the
# damage survey all use it), the way an NWS office rates a tornado off the radar before a survey: the 0.5 deg
# rotational velocity sets it (WSR-88D tornado-intensity studies, Smith et al. 2015, 2020: 33 kt EF1, 42 EF2,
# 52 EF3, 63 EF4, 74 EF5), a tornadic debris signature (CC under 0.8: debris lofted) makes it at least EF1 (under
# 0.6: EF2), and without one it is held to EF3.  The model's own peak wind only stands in when there is no Vrot.
# (Until 2026-11-03 the Vrot rating, on gentler steps, was averaged with the model wind's, which ran a step low.)
EF_WIND = (29.0, 38.0, 49.0, 60.0, 74.0, 89.0)      # m/s: EF0 .. EF5 lower bounds (3 s gusts)
EF_VROT_KT = (20.0, 33.0, 42.0, 52.0, 63.0, 74.0)   # kt of 0.5 deg Vrot: EF0 .. EF5
TDS_CC = 0.80                                       # CC this low in the tornado's echo: a debris signature
TDS_STRONG_CC = 0.60
STRONG_ROT = 25.7                                   # m/s (50 kt) of Vrot: very strong rotation.  A tornado under it always
                                                    # shows a CC drop, and is radar confirmed without waiting for one
RADAR_CONFIRM_FOR = 420.0                           # s: how long what a radar saw of a tornado counts (its slowest volume)


def ef_estimate(wind: float | None, vrot: float | None, cc: float | None, resolved: bool = False) -> int:
    """EF rating (0-5, -1 = not a tornado) from the radar's Vrot (m/s) and CC; the model's peak wind (m/s) when
    there is no Vrot.  ``resolved``: a tornado its grid resolves (find_vortex_tornadoes), rated on the model's own
    peak ground-relative wind like a damage survey (the EF swath's wind) -- the Vrot bands are real radars' (a
    tornado blurred by the beam): a 100-200 m grid's vortex read EF5 Vrot over EF2 winds."""
    def band(v, edges):
        return -1 if v is None else max([k for k, e in enumerate(edges) if v >= e], default=-1)
    if resolved and wind is not None:
        return min(band(wind, EF_WIND), 5)
    est = band(vrot * 1.943844 + 1e-6, EF_VROT_KT) if vrot is not None else band(wind, EF_WIND)
    tds = cc is not None and cc < TDS_CC
    if tds:
        est = max(est, 1 if cc >= TDS_STRONG_CC else 2)
    else:
        est = min(est, 3)
    return min(est, 5)


def lowlevel_vrot(uc, vc, z_h, dx: float, cyc: float = 1.0):
    """The rotational velocity (m/s) a radar would measure at each column: the strongest mean
    tangential wind on a circle about it (the vertical vorticity averaged over the disc, times half
    its radius) for radii up to TVS_RADIUS (2.5 cells at least), at its strongest in the lowest
    kilometre (where a 0.5-degree beam sees a TVS).  A compact vortex reads its own peak wind, a
    broad mesocyclone what turns within TVS_RADIUS.  ``uc``, ``vc``: the cell-centred winds
    (nz, ny, nx); ``z_h``: their heights (host)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    R = max(TVS_RADIUS, 2.5 * dx)
    # discs, not squares: the square of side 2R (rounded up to odd cells) took in 1.3-1.7x the
    # circle's area and read a circulation's Vrot 25-40% low
    discs = []
    for rad in sorted({max(dx, R / 3.0), max(dx, 2.0 * R / 3.0), R}):
        n = math.ceil(rad / dx - 1e-6)
        j, i = np.mgrid[-n:n + 1, -n:n + 1]
        d = ((i * i + j * j) * dx * dx <= rad * rad * (1.0 + 1e-6)).astype(np.float32)
        discs.append((rad, cp.asarray(d / d.sum())))
    top = max(int(np.searchsorted(np.asarray(z_h), 1000.0)), 1)
    best = None
    for k in range(min(top, uc.shape[0])):
        zeta = cyc * (cp.gradient(vc[k], dx, axis=1) - cp.gradient(uc[k], dx, axis=0))   # cyclonic positive
        for rad, disc in discs:
            v = ndimage.convolve(zeta, disc, mode="nearest") * (0.5 * rad)
            best = v if best is None else cp.maximum(best, v)
    return best


TORNADO_RADII = 17            # radii (0 .. reach) of the model's tangential wind a tornado replaces


def _peak_xy(a, j: int, i: int, f: "PatchRadarFields") -> tuple:
    """World x, y of a 2-D field's peak at cell (j, i), to a fraction of a cell: a parabola through the
    peak and its neighbours along each axis.  A circulation centred between cells (a 1 km grid's
    usual case) no longer snaps to one of them, 0.5-0.7 cells off its couplet."""
    import cupy as cp
    blk = cp.asnumpy(a[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]).astype(np.float64)
    cj, ci = min(j, 1), min(i, 1)

    def off(lo, c, hi):
        den = lo - 2.0 * c + hi
        return 0.0 if den >= 0.0 else max(-0.5, min(0.5, 0.5 * (lo - hi) / den))
    di = off(blk[cj, ci - 1], blk[cj, ci], blk[cj, ci + 1]) if 0 < ci < blk.shape[1] - 1 else 0.0
    dj = off(blk[cj - 1, ci], blk[cj, ci], blk[cj + 1, ci]) if 0 < cj < blk.shape[0] - 1 else 0.0
    return f.x0 + (i + 0.5 + di) * f.dx, f.y0 + (j + 0.5 + dj) * f.dx


def find_tornadoes(f: "PatchRadarFields", env) -> list:
    """The patch's tornadoes now, strongest first: vortices the grid resolves (a tight core of strong
    vorticity at the lowest level with 35+ m/s within 1 km of it) and ones below its reach under a
    TVS-like circulation (above).  Each sits on its circulation's centre -- the vorticity peak, or the
    strongest disc-mean rotation -- where the radar's couplet is, not on the fast flank where the
    storm's motion adds to the spin (the old debris cloud followed the 35 m/s winds there and sat 1-3 km
    off the couplet).  [{x, y, s: strength 0..1 over 35..80 m/s, ve: a sub-grid tornado's peak wind or None}]"""
    import cupy as cp
    from cupyx.scipy import ndimage
    dx = f.dx
    if dx <= VORTEX_DX:                             # the grid resolves the tornado: the vortex's own strength
        return find_vortex_tornadoes(f, env)
    found = []
    u0, v0 = f.uc[0], f.vc[0]                       # ground-relative, lowest level
    zeta = f.cyc * (cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0))      # cyclonic positive
    n = min(max(1, int(round(1000.0 / dx))), FEATURE_CELLS)
    # the core threshold grows as the grid resolves more of the vortex, until it resolves all of it (~30 m):
    # at 1.2 m it read 33 1/s, which no tornado reaches, and the finest zoom level found none
    peak = (zeta >= DEBRIS_ZETA_500M * 500.0 / max(dx, 30.0)) & (zeta == ndimage.maximum_filter(zeta, size=2 * n + 1))
    if bool(peak.any()):
        wmax = ndimage.maximum_filter(cp.hypot(u0, v0), size=2 * n + 1)
        jj, ii = cp.nonzero(peak)
        order = cp.argsort(-zeta[jj, ii])[:8]
        for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
            s = (float(wmax[j, i]) - DEBRIS_V0) / (DEBRIS_V1 - DEBRIS_V0)
            if s > 0.0:
                x, y = _peak_xy(zeta, j, i, f)
                vr = float(f.vrot[j, i]) if f.vrot is not None else float(wmax[j, i]) / TVS_GAIN
                found.append({"x": x, "y": y, "s": min(s, 1.0), "ve": None, "vrot": vr})
    # below the grid's reach: a TVS-like circulation in the lowest km, under a low-level updraft that
    # is stretching it, the tornado at its strongest rotation
    if dx < FEATURE_MIN_DX:                         # a grid this fine resolves its tornadoes: none below its reach
        return [d for d in _merge_tornadoes(found) if _tornado_allowed(f, env, d)]
    vrot = f.vrot if f.vrot is not None else lowlevel_vrot(f.uc, f.vc, env.z_h, dx, f.cyc)
    R = max(TVS_RADIUS, 2.5 * dx)
    m = max(3, int(round(2.0 * R / dx)) | 1)
    k1 = min(int(np.searchsorted(env.z_h, 1000.0)), f.nz - 1)
    lift = ndimage.maximum_filter(f.wc[k1], size=m) >= TVS_UPDRAFT
    vmax = ndimage.maximum_filter(vrot, size=2 * m + 1)
    centre = (vrot >= TVS_VROT) & lift & (vrot >= vmax)
    if bool(centre.any()):
        jj, ii = cp.nonzero(centre)
        order = cp.argsort(-vrot[jj, ii])[:8]
        for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
            x, y = _peak_xy(vrot, j, i, f)
            ve = min(DEBRIS_V0 + TVS_GAIN * (float(vrot[j, i]) - TVS_VROT), TVS_WIND_CEIL)
            if ve >= DEBRIS_V0:
                s = (min(ve, TVS_WIND_MAX) - DEBRIS_V0) / (DEBRIS_V1 - DEBRIS_V0)
                found.append({"x": x, "y": y, "s": s, "ve": ve,
                              "vrot": float(vrot[j, i])})
    return [d for d in _merge_tornadoes(found) if _tornado_allowed(f, env, d)]


def vortex_profile(u, v, x: float, y: float, f: "PatchRadarFields", reach: float = VORTEX_RMAX * 1.5, na: int = 24):
    """(radii m, azimuthal-mean tangential wind m/s, + anticlockwise) about world point (x, y) from the cell-centred
    lowest-level winds u, v of fields f (bilinear on rings): the translation's share averages out round a ring."""
    import cupy as cp
    from cupyx.scipy import ndimage
    dx = f.dx
    rr = np.arange(1, max(3, int(reach / dx)) + 1) * dx
    th = np.arange(na) * (2.0 * math.pi / na)
    X = x + rr[:, None] * np.cos(th)[None]
    Y = y + rr[:, None] * np.sin(th)[None]
    gi, gj = (X - f.x0) / dx - 0.5, (Y - f.y0) / dx - 0.5
    co = cp.asarray(np.stack([gj.ravel(), gi.ravel()]), dtype=cp.float32)
    uu = ndimage.map_coordinates(u.astype(cp.float32), co, order=1, mode="nearest").reshape(X.shape)
    vv = ndimage.map_coordinates(v.astype(cp.float32), co, order=1, mode="nearest").reshape(X.shape)
    s, c = cp.asarray(np.sin(th), cp.float32), cp.asarray(np.cos(th), cp.float32)
    vt = cp.asnumpy((vv * c[None] - uu * s[None]).mean(axis=1))
    return rr, vt


def find_vortex_tornadoes(f: "PatchRadarFields", env) -> list:
    """The tornadoes of a grid that resolves them (VORTEX_DX), by the vortex's own strength: lowest-level vorticity
    maxima (VORTEX_ZETA), each a tornado when its azimuthal-mean tangential wind peaks at VORTEX_VT or more within
    VORTEX_RMAX of it and its strongest ground-relative wind inside VORTEX_REACH_X of that radius is EF0 or more.
    Only pushes and eyewalls still rule one out (no updraft-age or outflow gates).  As find_tornadoes returns them,
    with "vt" (peak tangential wind) and "rmax" (its radius, m) too."""
    import cupy as cp
    from cupyx.scipy import ndimage
    dx = f.dx
    u0, v0 = f.uc[0], f.vc[0]
    zeta = f.cyc * (cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0))      # cyclonic positive
    n = min(max(1, int(round(500.0 / dx))), FEATURE_CELLS)
    peak = (zeta >= VORTEX_ZETA) & (zeta == ndimage.maximum_filter(zeta, size=2 * n + 1))
    if not bool(peak.any()):
        return []
    spd = cp.hypot(u0, v0)
    vt_need = VORTEX_VT + (VORTEX_VT_COARSE - VORTEX_VT) * min(max((dx - 100.0) / (VORTEX_DX - 100.0), 0.0), 1.0)
    jj, ii = cp.nonzero(peak)
    order = cp.argsort(-zeta[jj, ii])[:8]
    found = []
    for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
        x, y = _peak_xy(zeta, j, i, f)
        rr, vt = vortex_profile(u0, v0, x, y, f)
        vt = f.cyc * vt                                  # cyclonic positive
        k = int(np.argmax(vt))
        m = max(1, int(math.ceil(VORTEX_REACH_X * rr[k] / dx)))
        blk = spd[max(j - m, 0):j + m + 1, max(i - m, 0):i + m + 1]
        wmax = float(blk.max()) if blk.size else 0.0
        if vt[k] < vt_need or rr[k] > VORTEX_RMAX:
            continue
        if wmax < EF_WIND[0]:
            continue
        found.append({"x": x, "y": y, "s": min(max((wmax - DEBRIS_V0) / (DEBRIS_V1 - DEBRIS_V0), 0.02), 1.0),
                      "ve": None, "vrot": float(vt[k]), "vt": float(vt[k]), "rmax": float(rr[k]), "wmax": wmax})
    ok = getattr(env, "tornado_forced", None)       # storm-start / nudger pushes, hurricane eyewalls
    return [d for d in _merge_tornadoes(found, within=max(4.0 * dx, 400.0)) if ok is None or not ok(d["x"], d["y"])]


def _tornado_allowed(f: "PatchRadarFields", env, d: dict) -> bool:
    """A circulation is a tornado only with outflow air near it, under a mature storm (TORNADO_COLD)."""
    import cupy as cp
    thp0 = getattr(f, "thp0", None)
    if thp0 is not None:
        n = max(1, int(round(TORNADO_COLD_KM * 1000.0 / f.dx)))
        i, j = int((d["x"] - f.x0) / f.dx), int((d["y"] - f.y0) / f.dx)
        blk = thp0[max(j - n, 0):j + n + 1, max(i - n, 0):i + n + 1]
        cold = float(cp.min(blk)) if blk.size else 99.0
        need = TORNADO_COLD_STRONG if (d.get("vrot") or 0.0) >= TORNADO_STRONG_VROT else TORNADO_COLD
        near = getattr(env, "tornado_near", None)
        if cold > need and not (near is not None and near(d["x"], d["y"])):
            return False
    ok = getattr(env, "tornado_ok", None)
    return ok is None or bool(ok(d["x"], d["y"]))


def _merge_tornadoes(found: list, within: float = 2000.0) -> list:
    """One tornado per circulation: those within ``within`` m of a stronger one join it (a resolved
    vortex and the TVS of the same circulation; neighbouring patches)."""
    out = []
    for d in sorted(found, key=lambda d: -d["s"]):
        near = next((o for o in out if math.hypot(o["x"] - d["x"], o["y"] - d["y"]) < within), None)
        if near is None:
            out.append(dict(d))
        elif d["ve"] is not None:
            near["ve"] = max(near["ve"] or 0.0, d["ve"])
        if near is not None:
            near["vrot"] = max(near.get("vrot") or 0.0, d.get("vrot") or 0.0)
    return out


# A tornado's debris ball builds up over minutes as it lofts debris and falls out after the tornado
# ends, and its sub-grid winds grow in and die away over ~45 s: followed from radar refresh to refresh
# (TornadoTracker), a debris ball no longer pops up at full strength (it started at 35 dBZ) nor
# flickers on and off with each refresh's detection.  Its echo builds evenly in dB, from DEBRIS_DB
# below its full strength to full over DEBRIS_BUILD (growing from half its size and deepening; a CC
# dip that spreads and deepens over three or four low-level scans), and fades the same way over
# DEBRIS_FALL once the tornado is lost.  (Growing evenly in Z, as debris loads would, it read nearly
# full one volume after it began: dBZ is a log scale.)  Meanwhile its strength follows the
# tornado's (DEBRIS_UP, DEBRIS_DOWN).
DEBRIS_DEPTH = 6500.0         # m: the debris' e-folding depth of a violent tornado's ball, past 500 m
DEBRIS_TOP = 13716.0          # m (45,000 ft): no debris above, faded out over the 1.5 km below
DEBRIS_RHO_TOP = 0.97         # the debris' CC by DEBRIS_TOP: its drop shallower the higher it is lofted
DEBRIS_BUILD = 300.0          # s: a new tornado's debris ball, from barely there to full
DEBRIS_FALL = 900.0           # s: ... and back once the tornado is lost (15 min: it fell out within two or three scans at 480 s)
DEBRIS_DB = 30.0              # dB below full strength when barely there
DEBRIS_UP = 100.0             # s: the debris following a strengthening tornado (e-folding time)
DEBRIS_DOWN = 300.0           # s: ... a weakening one
# The ball used to be dropped outright once the tornado's strength (or its debris', which follows it down over DEBRIS_DOWN) was
# under DEBRIS_STRONG: a tornado weakening past EF2, or roping out, lost a full-strength ball in one refresh.  Now the ball eases
# out across the band under it: its build-up is scaled by debris_vis (1 from DEBRIS_STRONG up, 0 at DEBRIS_VIS_LO of it), a smooth step.
DEBRIS_VIS_LO = 0.45          # x DEBRIS_STRONG's strength: the ball is gone below this


def strength(wind: float) -> float:
    """A tornado's strength on the debris' scale: 0 at DEBRIS_V0, 1 at DEBRIS_V1 (m/s)."""
    return (wind - DEBRIS_V0) / (DEBRIS_V1 - DEBRIS_V0)


def debris_vis(m: float, strong: float) -> float:
    """0..1: how much of its build-up a tornado of strength ``m`` (0..1; ``strong``: DEBRIS_STRONG's) shows, a smooth step."""
    lo = DEBRIS_VIS_LO * strong
    x = min(max((m - lo) / max(strong - lo, 1e-6), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def debris_built(g: float) -> float:
    """The share of its full echo (linear Z) a ball built up to ``g`` (0..1) shows: even in dB from DEBRIS_DB below, nothing in the first 10%."""
    g = min(max(g, 0.0), 1.0)
    return 10.0 ** (-0.1 * DEBRIS_DB * (1.0 - g)) * min(g / 0.1, 1.0)
TVS_RAMP = 45.0               # s: a sub-grid tornado's winds growing in / dying away
TRACK_REACH = 3000.0          # m (+ 30 m/s x the time since): a tornado found again continues its track
# ... if it was lost for no longer than this.  A lost tornado stays in the tracker while its debris falls out (up to
# EJECT_FALL), drifting on at its last motion; before this limit a new tornado from the storm's next mesocyclone
# found near that drifting spot, even 8.6 min later (seed 20261112, +55.8 -> +64.4), continued the old one's track,
# so the survey showed one EF5 path where there were two tornadoes.  Lost longer: a new tornado, a new track.
TORNADO_REJOIN = 180.0        # s


@dataclass
class Tornado:
    """One tornado from radar refresh to refresh: where it is and its motion, its strength now (s,
    0..1 over 35..80 m/s), a sub-grid one's peak wind (ve), the strength of its debris (a), and how
    far its debris ball has built up (g, 0..1) and its sub-grid winds have grown in (aw, 0..1)."""
    x: float
    y: float
    s: float = 0.0
    ve: float | None = None
    a: float = 0.0
    g: float = 0.0
    aw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    found: bool = True
    seen: float = 0.0             # s it has been found for, without a gap (TORNADO_CONFIRM)
    vrot: float = 0.0             # m/s: the model's low-level rotation at it (lowlevel_vrot)
    id: int = 0                   # TornadoTracker's number for it (its track)
    ej: float = 0.0               # 0..1: how much debris it has thrown out around itself (_debris_ejection)
    wm: float | None = None       # m/s: a resolved one's (find_vortex_tornadoes) peak ground-relative wind now
    lost: float = 0.0             # s since it was last found (TORNADO_REJOIN)
    shape: int = 0                # its debris' own random shape (_debris_shape)
    tds_t: float = -1.0e9         # when a radar last saw its debris signature (CC under TDS_CC) ...
    rot_t: float = -1.0e9         # ... and very strong rotation (STRONG_ROT) at it (Simulation._sample_tornadoes)

    def radar_confirmed(self, t: float) -> bool:
        """A radar has it now, no spotter needed: a debris signature, or very strong rotation."""
        return t - max(self.tds_t, self.rot_t) <= RADAR_CONFIRM_FOR

    @classmethod
    def grown(cls, d: dict) -> "Tornado":
        """A tornado found once, its debris and winds fully grown (fields built alone)."""
        return cls(d["x"], d["y"], s=d["s"], ve=d["ve"], a=d["s"], g=1.0, aw=1.0, seen=TORNADO_CONFIRM,
                   vrot=d.get("vrot") or 0.0, wm=d.get("wmax"), shape=_shape_of(d, 0.0))


def _shape_of(d: dict, t: float) -> int:
    """A new tornado's own shape: from where and when it was first found."""
    return zlib.crc32(f"{d['x']:.0f},{d['y']:.0f},{t:.0f}".encode()) & 0x3FFFFFFF


class TornadoTracker:
    """A run's tornadoes from radar refresh to refresh.  Each refresh's tornadoes continue the nearest
    track; a debris ball builds up while its tornado is found (DEBRIS_BUILD), its strength following
    the tornado's (DEBRIS_UP, DEBRIS_DOWN), and falls out once it is lost (DEBRIS_FALL, drifting on at
    the tornado's last motion); sub-grid winds grow in and die away (TVS_RAMP).  A watchdog rollback
    (time going back) starts it again."""

    def __init__(self):
        self.items: list[Tornado] = []
        self.t = None
        self._next = 1

    def update(self, t: float, found: list) -> list:
        if self.t is not None and t < self.t - 1.0:
            self.items, self.t = [], None
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        for c in self.items:                         # where each was heading
            c.x += c.vx * dt
            c.y += c.vy * dt
        pairs = sorted((math.hypot(c.x - d["x"], c.y - d["y"]), ci, di)
                       for ci, c in enumerate(self.items) for di, d in enumerate(found)
                       if c.found or c.lost + dt <= TORNADO_REJOIN)    # lost too long: only its debris is left
        reach = TRACK_REACH + 30.0 * dt
        used_c, used_d = set(), set()
        for dist, ci, di in pairs:
            if dist > reach or ci in used_c or di in used_d:
                continue
            used_c.add(ci)
            used_d.add(di)
            c, d = self.items[ci], found[di]
            if dt > 0.0:                             # its motion, from where it was found last time
                vx = (d["x"] - (c.x - c.vx * dt)) / dt
                vy = (d["y"] - (c.y - c.vy * dt)) / dt
                sp = math.hypot(vx, vy)
                if sp > 45.0:
                    vx, vy = vx * 45.0 / sp, vy * 45.0 / sp
                w = min(1.0, dt / 120.0)
                c.vx, c.vy = c.vx + w * (vx - c.vx), c.vy + w * (vy - c.vy)
            c.x, c.y, c.s, c.found = d["x"], d["y"], d["s"], True
            c.vrot = d.get("vrot") or c.vrot
            c.wm = d.get("wmax")                     # resolved now or not (a coarser grid's detection: None)
            if d["ve"] is not None:
                c.ve = d["ve"]
        for ci, c in enumerate(self.items):
            if ci not in used_c:
                c.s, c.found = 0.0, False
            c.seen = c.seen + dt if c.found else 0.0
            c.lost = 0.0 if c.found else c.lost + dt
            if dt > 0.0:
                if c.found and c.seen < TORNADO_CONFIRM and c.g <= 0.0:
                    continue                         # not yet confirmed: no winds, no debris
                if c.found:
                    aim = c.s                        # very strong rotation always lofts enough for a CC drop
                    if c.vrot >= STRONG_ROT or t - c.rot_t <= RADAR_CONFIRM_FOR:
                        aim = max(aim, 1.05 * strength(DEBRIS_STRONG))
                    c.a += (aim - c.a) * (1.0 - math.exp(-dt / (DEBRIS_UP if aim > c.a else DEBRIS_DOWN)))
                    c.g = min(1.0, c.g + dt / DEBRIS_BUILD)
                    if c.a >= EJECT_MIN:            # a strong tornado keeps throwing debris out
                        c.ej = min(1.0, c.ej + dt / EJECT_BUILD * min(1.0, c.a / 0.6))
                else:                                # its debris falling out where it drifts
                    c.g = max(0.0, c.g - dt / DEBRIS_FALL)
                if not c.found or c.a < EJECT_MIN:
                    c.ej = max(0.0, c.ej - dt / EJECT_FALL)
                aim = 1.0 if c.found and c.ve is not None else 0.0
                c.aw += (aim - c.aw) * (1.0 - math.exp(-dt / TVS_RAMP))
        # tornadoes found for the first time: nothing lofted yet, no winds of their own yet
        for di, d in enumerate(found):
            if di not in used_d:
                self.items.append(Tornado(d["x"], d["y"], s=d["s"], ve=d["ve"], a=d["s"], vrot=d.get("vrot") or 0.0,
                                          id=self._next, wm=d.get("wmax"), shape=_shape_of(d, t)))
                self._next += 1
        self.items = [c for c in self.items if c.found or c.g > 0.0 or c.aw > 0.01 or c.ej > 0.01]
        # what the radar sees: confirmed tornadoes, and the debris and winds of lost ones dying away
        return [c for c in self.items if c.seen >= TORNADO_CONFIRM or c.g > 0.0 or c.aw > 0.01 or c.ej > 0.01]


# The sub-grid tornado as the radar sees it (the user, 2026-11-15: "tone it down", of an EF5 couplet reading 140-170
# kt at 115-120 km, past anything a WSR-88D has measured that far out).  Its estimated wind (ve) is a ground-relative
# peak: the tornado's spin plus its own motion on the side where the two add.  The radar added it as spin on top of
# the model's winds, which already carry the storm's motion, so the motion was counted twice (one side ~35 kt too
# strong for a storm moving 18 m/s).  Its spin is now ve less the tornado's motion (TVS_MOTION_MAX at most; never
# under TVS_SPIN_MIN of ve).  And it was full strength from the ground to 1-3 km; a tornado's winds are strongest in
# the lowest few hundred metres and weaken with height (mobile Doppler studies: ~20-40% less by 1-3 km), where a
# 0.5-degree beam 100 km out looks.  So: TVS_ALOFT of its ground strength at its full-strength top.  The EF
# estimate is the radar's Vrot on the NWS's tables (ef_estimate), so it now rates as such a radar would.
# The tornado cyclone (the user, 2026-11-15, of a couplet 100-130 km out whose inbound and outbound peaks were
# thin spikes a gate or two wide with weak wind between and round them: "more connected TVS couplets ... and
# fuller", beside Mayfield's, Moore's, Tuscaloosa's and Joplin's).  The tornado's own winds reached 1.5 km and
# began fading at 750 m: less than a beam's width that far out, so its two sides half cancelled in the beam and
# what was left was a spike.  A violent tornado sits in a tornado cyclone: the low-level mesocyclone drawn in round
# it, 1-2.5 km across at its strongest with about half the tornado's wind, falling off slowly outside (mobile and
# WSR-88D studies of violent tornadoes: Vrot 35-55 m/s over a 1-2 km couplet).  That is what a WSR-88D's couplet
# is at range: two broad lobes that meet at the tornado.  So round the tornado's Rankine vortex the radar adds
# one TC_CORE_X times as wide with TC_FRAC of its wind, falling as r^-TC_DECAY, out to TC_REACH_X of its core
# (fading into the model's own winds over the outer half, as before; never weaker than the model's).
TC_FRAC = 0.55
TC_CORE_X = 3.0               # x the tornado's core radius (150-400 m): 450-1200 m
TC_DECAY = 0.6
TC_REACH_X = 4.0              # x the tornado cyclone's core: 1.8-4.8 km
TVS_MOTION_MAX = 25.0         # m/s
TVS_SPIN_MIN = 0.75
TVS_ALOFT = 0.7


def tvs_spin(c) -> float:
    """A sub-grid tornado's peak tangential (spin) wind, m/s: its ground-relative ve less its own motion."""
    mv = min(math.hypot(float(getattr(c, "vx", 0.0) or 0.0), float(getattr(c, "vy", 0.0) or 0.0)), TVS_MOTION_MAX)
    return max(float(c.ve) - mv, TVS_SPIN_MIN * float(c.ve))


def tornado_winds(f: "PatchRadarFields", tors: list, z_h):
    """sample_sweep's sub-grid tornadoes: (n, 7) float32 [x, y, peak wind, core radius, reach,
    full-strength top, grown-in fraction], and the model's own mean tangential wind about each
    (n, levels, TORNADO_RADII), up to 2 km above the highest top, which their winds replace.
    ``z_h``: the levels' heights (host)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    rows = []
    for c in tors:
        s = min(max((c.ve - DEBRIS_V0) / (DEBRIS_V1 - DEBRIS_V0), 0.0), 1.0)
        core = 150.0 + 250.0 * s
        rows.append((c.x, c.y, f.cyc * tvs_spin(c), core, max(TVS_RADIUS, 2.5 * f.dx, TC_REACH_X * TC_CORE_X * core),
                     1000.0 + 2000.0 * s, min(max(c.aw, 0.0), 1.0)))
    tor = np.array(rows, np.float32)
    nk = min(int(np.searchsorted(np.asarray(z_h), float(tor[:, 5].max()) + 2000.0)) + 2, f.nz)
    na = 16
    th = np.arange(na) * (2.0 * math.pi / na)
    sin_t, cos_t = cp.asarray(np.sin(th), cp.float32), cp.asarray(np.cos(th), cp.float32)
    tables = []
    for x, y, _, _, reach, _, _ in tor:          # (the model's cyclonic tangential wind about each)
        rr = np.linspace(0.0, float(reach), TORNADO_RADII)
        gi = ((x + rr[:, None] * np.cos(th)) - f.x0) / f.dx - 0.5        # (radii, azimuths)
        gj = ((y + rr[:, None] * np.sin(th)) - f.y0) / f.dx - 0.5
        pts = TORNADO_RADII * na
        coords = cp.asarray(np.stack([np.repeat(np.arange(nk), pts), np.tile(gj.ravel(), nk),
                                      np.tile(gi.ravel(), nk)]), dtype=cp.float32)
        u = ndimage.map_coordinates(f.uc[:nk], coords, order=1, mode="nearest").reshape(nk, TORNADO_RADII, na)
        v = ndimage.map_coordinates(f.vc[:nk], coords, order=1, mode="nearest").reshape(nk, TORNADO_RADII, na)
        tables.append(f.cyc * (v * cos_t - u * sin_t).mean(axis=2))   # cyclonic (counter-clockwise in the north)
    return tor, cp.ascontiguousarray(cp.stack(tables), dtype=cp.float32)


# Hooks.  A 1-km model draws the rain wrapping round a low-level mesocyclone as a thin, weak spiral
# (25-35 dBZ), often with a weak-echo hole 2-5 km wide at its centre where the tornado is; a radar
# shows a bright band (40-50 dBZ) running into a tip on the tornado.  Near strong low-level rotation,
# in the lowest ~2-3 km: gaps narrower than ~2 x HOOK_JOIN are closed, and the hole at the
# circulation's centre up to ~2 x HOOK_TIP (a grey-scale closing in dBZ: what is narrower than the
# disc fills in with the echo around it; edges and anything wider -- an inflow notch, the weak echo
# region aloft -- stay as they are); then the echo there is brightened, HOOK_GAIN of the way up to
# HOOK_BELOW_CORE under the storm's core, the tip HOOK_TIP_GAIN of the way (clear air is left alone,
# so the notch stays clear and the hook's edges sharpen).  The tip is on the circulation's centre,
# where find_tornadoes puts the tornado, its couplet and its debris ball: the ball sits in the tip,
# never in a hole or out on its own.
HOOK_JOIN = 1500.0            # m: radius of the closing disc
HOOK_TIP = 2500.0             # m: ... at the circulation's centre (full within it, none beyond twice it)
HOOK_REACH = 8000.0           # m from the circulation's centre (full within half of it)
HOOK_VROT = (10.0, 18.0)      # m/s of low-level rotation (lowlevel_vrot): none .. full
# The hook & notch physics' gate (meso.py) reads its couplet thresholds from _hook_vrot: HOOK_VROT on grids of
# 500 m or finer, HOOK_VROT_COARSE on 1 km or coarser (there lowlevel_vrot's discs are 1-2.5 km and the model
# spreads a mesocyclone over several cells, so the same storm reads weaker: a 1 km supercell's TOR-warned
# meso 12-13 m/s), as 2.1's hook overlay had them
HOOK_VROT_COARSE = (6.5, 13.0)
HOOK_UPDRAFT = 2.0            # m/s at ~1 km within TVS_RADIUS of it (a mesocyclone, not gust-front shear)
HOOK_TOP = (2000.0, 3000.0)   # m: full below, nothing above
HOOK_GAIN = 0.65              # of the way from an echo's dBZ up to ...
HOOK_TIP_GAIN = 0.9
HOOK_BELOW_CORE = 6.0         # dB below the storm's core: the strongest echo within HOOK_CORE at that height
HOOK_CORE = 12000.0           # m
HOOK_ECHO = (5.0, 25.0)       # dBZ: echo weaker than the first left alone (clear air), from the second brightened fully
# Sharper echo everywhere: each cell's dBZ pushed away from its neighbours' smooth mean (an unsharp
# mask) but never past the highest or lowest of the cells within ``reach``, so it makes no new extremes,
# halos or rings.  The model's numerical smoothing spreads gradients over several cells; this gives back
# some of the sharpness of a radar's hook edges and notches, more on coarse grids.  A 1 km grid spreads an
# edge over 3-5 cells, which a radar's 250 m gates show whole close in (beyond ~100 km its beam blurs as
# much): there it is sharpened over a wider mean (sigma 1.5 cells) and may reach the extremes two cells off.
SHARPEN = ((250.0, 0.4, 1.0), (500.0, 0.55, 1.0), (1000.0, 1.5, 1.5))      # (dx m, amount, sigma cells)
SHARPEN_WIDE_DX = 750.0       # m: grids this coarse or coarser reach two cells (5 x 5), finer ones one (3 x 3)


def _rescale(f, k1: int, z_new, fill_zdr_db: float = 0.5) -> None:
    """New Zh for levels below k1, the cells' own ZDR and CC kept (echo where there was none: rain's)."""
    import cupy as cp
    zh, zv, rz = f.zh[:k1], f.zv[:k1], f.rz[:k1]
    had = zh > 1.0e-3
    ratio = cp.where(had, z_new / cp.maximum(zh, 1.0e-3), 1.0)
    zv_new = cp.where(had, zv * ratio, z_new / 10.0 ** (0.1 * fill_zdr_db))
    rz_new = cp.where(had, rz * ratio, 0.99 * cp.sqrt(z_new * zv_new))
    f.zh[:k1], f.zv[:k1], f.rz[:k1] = z_new, zv_new, rz_new


def _closing(D, rad_cells: float):
    """Grey-scale closing of each level of D (levels, y, x) with a disc of ``rad_cells`` (one at least)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    rad = max(1.0, rad_cells)
    n = int(math.ceil(rad - 1e-6))
    j2, i2 = np.mgrid[-n:n + 1, -n:n + 1]
    disc = cp.asarray((i2 * i2 + j2 * j2 <= rad * rad + 1e-6)[None])
    return ndimage.minimum_filter(ndimage.maximum_filter(D, footprint=disc), footprint=disc)


def _hook_vrot(dx: float) -> tuple:
    """HOOK_VROT on grids of 500 m or finer, HOOK_VROT_COARSE on 1 km or coarser, in between by dx."""
    t = min(1.0, max(0.0, (dx - 500.0) / 500.0))
    return tuple(a + t * (b - a) for a, b in zip(HOOK_VROT, HOOK_VROT_COARSE))


def connect_hooks(f: "PatchRadarFields", env) -> None:
    """The hook joined to its tip on the circulation's centre and brightened, around strong low-level
    rotation (see HOOK_JOIN)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    vrot, dx = f.vrot, f.dx
    if vrot is None:
        return
    pk = ndimage.maximum_filter(vrot, size=max(3, int(round(4000.0 / dx)) | 1))
    # the mesocyclone, by an updraft at ~1 km beside it (not shear along a gust front)
    m = max(3, int(round(2.0 * max(TVS_RADIUS, 2.5 * dx) / dx)) | 1)
    kw = min(int(np.searchsorted(env.z_h, 1000.0)), f.nz - 1)
    anchors = (vrot >= HOOK_VROT[0]) & (vrot >= pk) & (ndimage.maximum_filter(f.wc[kw], size=m) >= HOOK_UPDRAFT)
    if not bool(anchors.any()):
        return
    jj, ii = cp.nonzero(anchors)
    order = cp.argsort(-vrot[jj, ii])[:8]
    X = f.x0 + (cp.arange(f.nx, dtype=cp.float32) + 0.5) * dx
    Y = f.y0 + (cp.arange(f.ny, dtype=cp.float32) + 0.5) * dx
    W = cp.zeros((f.ny, f.nx), cp.float32)                   # the hook
    Wt = cp.zeros((f.ny, f.nx), cp.float32)                  # its tip
    for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
        strength = min(1.0, (float(vrot[j, i]) - HOOK_VROT[0]) / (HOOK_VROT[1] - HOOK_VROT[0]))
        x, y = _peak_xy(vrot, j, i, f)                       # where find_tornadoes puts a tornado
        r = cp.sqrt((X[None, :] - x) ** 2 + (Y[:, None] - y) ** 2)
        t = cp.clip(2.0 - 2.0 * r / HOOK_REACH, 0.0, 1.0)
        W = cp.maximum(W, strength * t * t * (3.0 - 2.0 * t))
        t = cp.clip(2.0 - r / HOOK_TIP, 0.0, 1.0)
        Wt = cp.maximum(Wt, strength * t * t * (3.0 - 2.0 * t))
    zh_lev = np.asarray(env.z_h)
    k1 = int(np.searchsorted(zh_lev, HOOK_TOP[1]))
    if k1 <= 0:
        return
    wz = cp.asarray(np.clip((HOOK_TOP[1] - zh_lev[:k1]) / (HOOK_TOP[1] - HOOK_TOP[0]), 0.0, 1.0),
                    cp.float32)[:, None, None]
    W, Wt = W[None] * wz, Wt[None] * wz
    D = 10.0 * cp.log10(cp.maximum(f.zh[:k1], 1.0e-3))
    # joined: narrow gaps, and the hole at the centre, filled with the echo around them
    D1 = D + cp.maximum(W * (_closing(D, HOOK_JOIN / dx) - D), Wt * (_closing(D, HOOK_TIP / dx) - D))
    # brightened toward the core
    n = max(1, int(round(HOOK_CORE / dx)))
    core = ndimage.maximum_filter(D1, size=(1, 2 * n + 1, 2 * n + 1))
    t = cp.clip((D1 - HOOK_ECHO[0]) / (HOOK_ECHO[1] - HOOK_ECHO[0]), 0.0, 1.0)
    D1 += (cp.maximum(HOOK_GAIN * W, HOOK_TIP_GAIN * Wt) * t * t * (3.0 - 2.0 * t)
           * cp.maximum(core - HOOK_BELOW_CORE - D1, 0.0))
    del core, t
    add = D1 - D
    if float(add.max()) <= 0.05:
        return
    _rescale(f, k1, cp.where(add > 0.01, 10.0 ** (0.1 * D1), f.zh[:k1]).astype(cp.float32))


# Slim hooks (the run's "hook_slim" setting, off by default; the user, 2026-11-13: "in a lot of LP storms there is
# this detached debris ball thing ... can we have more slimmer and more connected looking hooks ... also
# represented in 1km"; and "do not make it default, as different environments carry different kind of hooks").
# On a 1 km grid the low-level circulation's centre -- where find_tornadoes puts the tornado, its couplet and its
# debris ball -- sits in the weak echo (5-30 dBZ) the model's broad hook curls round, 3-6 km from the core's 45+
# dBZ, so the ball shows on its own.  A radar shows a band 1-2 km wide running from the core's rear flank round the
# updraft into a tip on the tornado.  For each mesocyclone strong enough (SLIM_VROT x _hook_vrot's full value: about
# a tornado warning's couplet), a path is found from the circulation's centre to the core's echo -- the cheapest
# one, where the storm's own low-level echo is cheap to follow (its hook, where it has one), clear air dearer
# (SLIM_CLEAR), the updraft's core much dearer (SLIM_UPDRAFT: no rain falls in it, the notch stays open) and going
# back along the flow round that updraft, opening out, cheaper than against it (SLIM_TURN, SLIM_PITCH) -- and a
# narrow band of echo laid along it below HOOK_TOP: SLIM_DBZ where it leaves the core, SLIM_TIP_DB less at the
# tip, SLIM_WIDTH wide (one cell on a 1 km grid).  Echo is only ever raised, the storm's own shape decides where
# the hook runs (none where the tornado is already inside the core's echo, or no core within SLIM_REACH), and it
# is the radar's picture only: the model's rain is not touched.
SLIM_VROT = (0.9, 1.25)       # x _hook_vrot's full value: none .. full (11.7 .. 16.3 m/s on a 1 km grid)
SLIM_MAX = 6                  # mesocyclones a patch, strongest first
SLIM_REACH = 16000.0          # m of path at most
SLIM_PATH_DX = 500.0          # m: the path is found on cells this coarse at least (the nests)
SLIM_RHO = (1200.0, 2600.0)   # m: the centre the hook curls round, this far toward the low-level updraft
SLIM_CORE = (38.0, 48.0)      # dBZ: the core's echo starts SLIM_BELOW_CORE under its strongest, within these
SLIM_BELOW_CORE = 10.0
SLIM_W = 4.0                  # m/s at ~1 km: the updraft beside it
SLIM_CLEAR = 2.0              # x the cost more in clear air (25 dB or more under the core's echo)
SLIM_UPDRAFT = (8.0, 16.0, 4.0)   # m/s at ~1 km: no .. full extra cost, x that more
SLIM_TURN = 1.2               # x the cost more straight against the spiral
SLIM_PITCH = 0.35             # the spiral opens out this much per radian
SLIM_DBZ = (44.0, 54.0)       # dBZ of the band where it leaves the core (the core's threshold + 4, within these)
SLIM_TIP_DB = 3.0             # dB less at the tip
SLIM_WIDTH = 550.0            # m: its half width at the tip (0.6 cells at least), 1.6 x that at the core
SLIM_EDGE_DB = 25.0           # dB down one half width out
SLIM_ZDR_DB = 2.0             # dB: the ZDR of echo it makes where there was none (a hook's big drops)
_SLIM_NB = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def slim_hook_path(D, W, dx: float, cx: float, cy: float, cyc: float = 1.0):
    """The hook's centre line for a circulation at (cx, cy) (m from the first cell's centre) of a window of the
    low-level echo D (dBZ, ny x nx) and the ~1 km updraft W (m/s), both host arrays on cells of dx: (x, y, s, hit,
    thr) -- points every dx / 4 from the tip (s m along), ``hit`` where it enters the core's echo of ``thr`` dBZ
    -- or None (see SLIM_VROT)."""
    import heapq
    ny, nx = D.shape
    X, Y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    R = np.hypot(X - cx, Y - cy)
    near = R <= 12000.0
    i0, j0 = int(round(cx / dx)), int(round(cy / dx))
    if not (1 <= i0 < nx - 1 and 1 <= j0 < ny - 1):
        return None
    dcore = float(D[near].max())
    thr = min(max(dcore - SLIM_BELOW_CORE, SLIM_CORE[0]), SLIM_CORE[1])
    if dcore < thr + 2.0 or float(D[j0 - 1:j0 + 2, i0 - 1:i0 + 2].max()) >= thr:
        return None                       # no core, or the tornado is in its echo already: nothing to join
    # the updraft the hook curls round; none beside it: a quarter turn from the core, on the inflow side
    r6 = R <= 6000.0
    up = r6 & (W >= max(SLIM_W, 0.5 * float(W[r6].max())))
    ex = ey = 0.0
    if up.any():
        wt = W[up]
        ex, ey = float((wt * (X[up] - cx)).sum() / wt.sum()), float((wt * (Y[up] - cy)).sum() / wt.sum())
    off = math.hypot(ex, ey)
    if off < 500.0:
        cm = near & (D >= thr)
        bx, by = float((X[cm] - cx).mean()), float((Y[cm] - cy).mean())
        b = math.hypot(bx, by)
        if b < 1.0:
            return None
        ex, ey, off = cyc * by / b, -cyc * bx / b, 0.0
    else:
        ex, ey = ex / off, ey / off
    rho = min(max(off, SLIM_RHO[0]), SLIM_RHO[1])
    ox, oy = cx + rho * ex, cy + rho * ey
    ce = 1.0 + SLIM_CLEAR * np.clip((thr - D) / 25.0, 0.0, 1.0)
    cu = 1.0 + SLIM_UPDRAFT[2] * np.clip((W - SLIM_UPDRAFT[0]) / (SLIM_UPDRAFT[1] - SLIM_UPDRAFT[0]), 0.0, 1.0)
    cell = (ce * cu).tolist()
    rx, ry = X - ox, Y - oy
    rr = np.maximum(np.hypot(rx, ry), 1.0)
    rx, ry = rx / rr, ry / rr
    tx, ty = cyc * ry + SLIM_PITCH * rx, -cyc * rx + SLIM_PITCH * ry       # back along the flow, opening out
    tn = np.maximum(np.hypot(tx, ty), 1.0e-6)
    wdir = np.clip(rr / 1000.0, 0.0, 1.0)                                  # no direction at the centre itself
    tx, ty = (tx / tn * wdir).tolist(), (ty / tn * wdir).tolist()
    Dl = D.tolist()
    best = {(j0, i0): 0.0}
    prev = {}
    heap = [(0.0, 0.0, j0, i0)]
    end = None
    while heap:                           # Dijkstra, to the first cell of the core's echo
        c, s, j, i = heapq.heappop(heap)
        if c > best.get((j, i), 1.0e30):
            continue
        if Dl[j][i] >= thr:
            end = (j, i)
            break
        for dj, di in _SLIM_NB:
            jj, ii = j + dj, i + di
            if not (0 <= jj < ny and 0 <= ii < nx):
                continue
            ln = 1.4142135 if dj and di else 1.0
            s2 = s + ln * dx
            if s2 > SLIM_REACH:
                continue
            cs = (di * tx[j][i] + dj * ty[j][i]) / ln
            c2 = c + ln * cell[jj][ii] * (1.0 + SLIM_TURN * (1.0 - cs))
            if c2 < best.get((jj, ii), 1.0e30):
                best[(jj, ii)] = c2
                prev[(jj, ii)] = (j, i)
                heapq.heappush(heap, (c2, s2, jj, ii))
    if end is None:
        return None
    cells = [end]
    while cells[-1] in prev:
        cells.append(prev[cells[-1]])
    cells.reverse()
    if len(cells) < 2:
        return None
    px = np.array([cx] + [i * dx for _, i in cells[1:]], dtype=np.float64)
    py = np.array([cy] + [j * dx for j, _ in cells[1:]], dtype=np.float64)
    # on a little into the core, then the grid's staircase smoothed out of it (the tip stays on the tornado)
    ux, uy = px[-1] - px[-2], py[-1] - py[-2]
    un = max(math.hypot(ux, uy), 1.0)
    px, py = np.append(px, px[-1] + 1500.0 * ux / un), np.append(py, py[-1] + 1500.0 * uy / un)
    for _ in range(3):
        px[1:-1] = 0.25 * px[:-2] + 0.5 * px[1:-1] + 0.25 * px[2:]
        py[1:-1] = 0.25 * py[:-2] + 0.5 * py[1:-1] + 0.25 * py[2:]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
    sn = np.arange(0.0, s[-1], 0.25 * dx)
    return np.interp(sn, s, px), np.interp(sn, s, py), sn, float(s[-2]), thr


# HP hooks (the "hook_slim" setting's style "hp"; the user, 2026-11-14, with radar pictures of Greensburg 2007 and
# others: "these hooks are cool, but how do we get those more HP extreme curlier hooks").  The slim hook is a narrow
# band ending on the tornado.  A high-precipitation storm's is a wide band of heavy rain that winds once round
# before it ends there, with a small weak-echo eye inside the curl.  So the same path (the storm's own shape still
# decides where the hook runs) is carried on round one full turn (HP_TURN), cyclonically, on the side the hook
# already curls toward (its updraft: the eye sits about on it), from HP_CURL[0] out to HP_CURL[1] at the tornado,
# the hook's last HP_BLEND moved out to meet it; and the band is wider (HP_WIDTH, growing HP_GROW toward the core)
# and brighter (HP_DBZ, HP_TIP_DB less at the tip).  The radar's picture only, like the slim hook.
# Stubby (style "stubby"; the user, 2026-11-14: "can we have the hook also a bit more stubby like more closer to
# the FFD as an option"): the HP hook as a short, thick lobe of the core.  The tornado is where the model has it, so
# the hook cannot be made shorter than the gap to the core; it is made thick instead -- a neck that broadens
# STUBBY_GROW toward the core (about as wide as it is long, so it reads as part of the forward flank's echo, the
# notch between them narrowed) and at the core's own brightness (STUBBY_DBZ), ending in a tight curl (STUBBY_CURL: a
# knob, its eye a cell at most on a 1 km grid) that is drawn however near the core is.
# Rain-wrapped (style "wrapped"; the user, 2026-11-14: "how do we get a more rainwrapped hook"): the HP hook with
# the rain it wraps.  The HP style leaves an eye inside its curl and the notch between hook and forward flank open;
# a rain-wrapped storm has rain in both, the tornado buried in it.  So beside the HP band, all along it and round
# its curl, a curtain of rain is drawn on the hook's inner side (WRAP_OFF from its centre line, WRAP_W half wide,
# WRAP_DBZ: heavy rain, under the band's own echo so the curl still shows as its heaviest part): it fills the eye
# and the notch back to the forward flank.
# Curlier (the user, 2026-11-15, of a rain-wrapped hook that came out a thick blob on the tornado: "We need more
# curlyness in it, these looks off, and unnattural").  A real HP hook is a spiral: a broad neck off the core that
# thins as it winds in, its tail tight round a weak-echo eye (the occluded updraft, the RFD's clearing) with the
# tornado on that tail.  The curl had been a band of one width and brightness on a curve opening evenly, the rain
# curtain and the core's lobe so wide they buried the eye.  Now: the curl is a logarithmic spiral (tight at the
# tip, opening fast toward the hook: HP_CURL); the band tapers along it (HP_TAPER: thinner and HP_TAIL_DB fainter
# over the last of it, broadening HP_GROW toward the core, faster nearer the core); the eye (hook_eye: EYE_R of the
# curl's centre) is kept clear of the drawn echo, and the model's own echo there is taken down to EYE_DBZ, below
# the hook (rain-wrapped: some light rain left in it, the spiral still showing through); the curtain is lighter and
# narrower (moderate rain, under the band, so the band shows as the spiral it is), and the core's lobe narrower.
HOOK_STYLES = ("slim", "hp", "stubby", "wrapped", "classic")
WRAP_OFF = 2000.0             # m to the hook's inner side
WRAP_W = 1600.0               # m: the curtain's half width
WRAP_DBZ = (36.0, 42.0)       # dBZ (the core's threshold - 8, within these)
WRAP_EVERY = 3                # of the path's points
STUBBY_CURL = (1900.0, 900.0)     # m
STUBBY_WIDTH = 900.0              # m: its half width at the tip (0.6 cells at least)
STUBBY_GROW = 2.2
STUBBY_DBZ = (52.0, 60.0)         # dBZ where it leaves the core (the core's threshold + 10, within these)
HP_CURL = (2600.0, 1100.0)    # m: the curl's radius where the hook runs into it .. at its tip, on the tornado
HP_TURN = 2.0 * math.pi       # once round
HP_BLEND = 5000.0             # m of the hook moved out to meet the curl
HP_WIDTH = 650.0              # m: its half width at the tip, before the taper (0.6 cells at least)
HP_GROW = 1.8                 # ... x (1 + this) where it leaves the core
HP_DBZ = (50.0, 58.0)         # dBZ where it leaves the core (the core's threshold + 8, within these)
HP_TIP_DB = 2.0               # dB less at the tip
HP_TAPER = 3000.0             # m of path at the tip over which the band thins ...
HP_TAPER_W = 0.55             # ... to this of its width at the tip
HP_TAIL_DB = 3.0              # ... and fades this much more
EYE_R = 0.6                   # the eye's radius, of the curl's at the tip
EYE_DBZ = {"hp": 18.0, "stubby": 22.0, "wrapped": 32.0}     # dBZ at most in the eye's middle
EYE_EDGE_DB = 30.0            # dB more allowed at its rim


# A shorter hook (the "hook_slim" setting's "length_km"; the user, 2026-11-14, of the stubby style: "I mean more of
# a shorter hook option").  The tornado is where the model has it, a few km from the core, so the hook is as long
# as that gap -- unless the core comes nearer.  With a length set, the hook's path beyond that far from the tornado
# is drawn as core, not hook: a lobe of the core's own echo (SHORT_W half wide at most, 0.75 of what there is to
# fill in a small gap; SHORT_FLARE wider where it meets the core; the core's brightness SHORT_DBZ; growing in over
# SHORT_RAMP of path) reaching down from the forward flank.  Its rounded end is counted, so the hook that still shows
# is ``length`` long, of whichever style.  SHORT_MIN at least; 0: the hook as long as the gap.
SHORT_MIN = 2000.0            # m
SHORT_W = 1800.0              # m: the lobe's half width at its end, at most
SHORT_FLARE = 1.0             # ... x (1 + this) where it meets the core
SHORT_RAMP = 1500.0           # m of path
SHORT_DBZ = (52.0, 60.0)      # dBZ (the core's threshold + 10, within these)


# Stubby, as the user meant it (2026-11-15, with a radar picture of a supercell by Ponca City: "look how short and
# fat it is and close to it"): the hook a short, fat appendage hanging right off the core, its curl almost against
# the forward flank with only a slit of a notch between.  So the stubby style is always short (STUBBY_LEN when no
# length is set) and its core lobe fat (STUBBY_SHORT_W, not the other styles' narrower SHORT_W).
STUBBY_LEN = 3000.0           # m: the stubby hook's length when none is set
STUBBY_SHORT_W = 3200.0       # m: its lobe's half width at the end, at most


def short_fill(path, length: float, style: str = "slim") -> tuple:
    """For a hook of ``length`` m at most on slim_hook_path's ``path``: (metres of the path, at its core end, drawn
    as core; the lobe's half width at its end, m) -- (0, 0) with no length set or a path already that short.
    ``style`` "stubby": always short (STUBBY_LEN unless a length is set), its lobe fat (STUBBY_SHORT_W)."""
    if style == "stubby" and length <= 0.0:
        length = STUBBY_LEN
    room = path[3] - max(length, SHORT_MIN)
    if length <= 0.0 or room <= 0.0:
        return 0.0, 0.0
    half = min(max(0.75 * room, 1000.0), STUBBY_SHORT_W if style == "stubby" else SHORT_W)
    return max(room - 0.8 * half, 0.0), half          # the lobe's end is round: about 0.8 of its half width shows


def _curl_side(path, cyc: float = 1.0):
    """The unit vector to the hook's inner side at its tip (the side it curls toward), from slim_hook_path's path;
    None when it has no clear heading."""
    px, py, s = path[0], path[1], path[2]
    if len(px) < 3:
        return None
    k = min(int(np.searchsorted(s, 1500.0)), len(px) - 1)
    hx, hy = px[0] - px[k], py[0] - py[k]               # the way the hook runs into its tip
    hn = math.hypot(hx, hy)
    if hn < 1.0:
        return None
    return -cyc * hy / hn, cyc * hx / hn


def hook_eye(path, cyc: float = 1.0, style: str = "hp"):
    """The weak-echo eye inside an HP hook's curl, for slim_hook_path's (uncurled) path: (x, y, radius) m in its
    frame, or None (a slim hook, or one too short to curl)."""
    if style not in EYE_DBZ:
        return None
    r0, r1 = STUBBY_CURL if style == "stubby" else HP_CURL
    side = _curl_side(path, cyc)
    if side is None or path[3] < r0 + r1:
        return None
    return float(path[0][0] + r1 * side[0]), float(path[1][0] + r1 * side[1]), EYE_R * r1


def eye_cap(eye, X, Y, style: str, xp=np):
    """The most dBZ allowed on cells at (X, Y) round hook_eye's ``eye``: EYE_DBZ in its middle, EYE_EDGE_DB more at
    its rim, rising on out of it (no limit a little way off)."""
    d2 = ((X - eye[0]) ** 2 + (Y - eye[1]) ** 2) / (eye[2] * eye[2])
    return EYE_DBZ[style] + EYE_EDGE_DB * d2 * d2       # a flat floor, a steep rim


def hp_hook_path(path, cyc: float = 1.0, style: str = "hp", turn: float = 1.0):
    """slim_hook_path's path with an HP hook's curl: one cyclonic turn round a centre HP_CURL[1] to the hook's inner
    side of the tornado, ending on it (``style`` "stubby": STUBBY_CURL's tighter one).  The same tuple (x, y, s
    from the tip, hit, thr); the path itself when it is too short to curl (the core is within the curl's reach of
    the tornado).  ``turn``: how much of the curl has grown (0-1, HookGrowth): the tip winds round that much of the
    turn, the hook moving out toward it as it does."""
    px, py, s, hit, thr = path
    r0, r1 = STUBBY_CURL if style == "stubby" else HP_CURL
    turn = min(max(float(turn), 0.0), 1.0)
    if len(px) < 3 or hit < r0 + r1 or turn < 0.02:
        return path
    step = float(s[1] - s[0])
    side = _curl_side(path, cyc)
    if side is None:
        return path
    nx_, ny_ = side                                     # its inner side: the centre it curls round
    cx, cy = px[0] + r1 * nx_, py[0] + r1 * ny_
    # the hook's last HP_BLEND moved out to where the curl begins (r0 from the centre, beside the tip)
    w = np.clip(1.0 - s / min(HP_BLEND, max(hit, 1.0)), 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    qx, qy = px - (r0 - r1) * turn * nx_ * w, py - (r0 - r1) * turn * ny_ * w
    # the curl, from the tip back round to there (as much of it as has grown)
    n = max(int(math.ceil(HP_TURN * turn * 0.5 * (r0 + r1) / max(step, 1.0))), 4)
    th = np.linspace(0.0, HP_TURN * turn, n, endpoint=False)
    r = r1 * (r0 / r1) ** (th / HP_TURN)                # a logarithmic spiral: tight at the tip, opening outward
    a = math.atan2(-ny_, -nx_) - cyc * th
    lx, ly = cx + r * np.cos(a), cy + r * np.sin(a)
    if turn >= 0.999:                                   # the whole turn ends where the hook comes in: one line
        ax, ay = np.concatenate([lx, qx]), np.concatenate([ly, qy])
        sa = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ax), np.diff(ay)))])
        sn = np.arange(0.0, sa[-1], step)
        return np.interp(sn, sa, ax), np.interp(sn, sa, ay), sn, float(sa[-1] - (s[-1] - hit)), thr
    # part of it: the curl hangs off the tip and the hook comes in beside it (each sampled on its own, so no
    # straight line is drawn across from the curl's end to the hook)
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(lx), np.diff(ly)))])
    sq = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(qx), np.diff(qy)))])
    snl, snq = np.arange(0.0, sl[-1] + 1.0e-6, step), np.arange(0.0, sq[-1], step)
    curl_len = float(sl[-1])
    return (np.concatenate([np.interp(snl, sl, lx), np.interp(snq, sq, qx)]),
            np.concatenate([np.interp(snl, sl, ly), np.interp(snq, sq, qy)]),
            np.concatenate([snl, curl_len + step + snq]), curl_len + step + float(sq[-1] - (s[-1] - hit)), thr)


def slim_hook_band(path, X, Y, dx: float, xp=np, style: str = "slim", fill: tuple = (0.0, 0.0), cyc: float = 1.0,
                   wrap: float = 1.0, eye=None):
    """The band's dBZ on cells at (X, Y) (m, the path's origin; arrays of ``xp``) of a grid of dx: far below any
    echo away from it.  ``style`` "hp": the wide, bright band of an HP hook (HP_*), for hp_hook_path's path.
    ``fill``: this much of the path at its core end is a lobe of the core instead (short_fill).  ``eye``: hook_eye's,
    kept clear."""
    px, py, s, hit, thr = path
    f = np.clip(s / max(hit, 1.0), 0.0, 1.0)
    if style == "stubby":
        d_att = min(max(thr + 10.0, STUBBY_DBZ[0]), STUBBY_DBZ[1])
        dbz, wid = d_att - HP_TIP_DB * (1.0 - f), max(STUBBY_WIDTH, 0.7 * dx) * (1.0 + STUBBY_GROW * f)
    elif style in ("hp", "wrapped"):
        d_att = min(max(thr + 8.0, HP_DBZ[0]), HP_DBZ[1])
        t = np.clip(s / HP_TAPER, 0.0, 1.0)            # 0 at the tip: the spiral's tail, thin and fainter
        t = t * t * (3.0 - 2.0 * t)
        dbz = d_att - HP_TIP_DB * (1.0 - f) - HP_TAIL_DB * (1.0 - t)
        wid = np.maximum(HP_WIDTH * (HP_TAPER_W + (1.0 - HP_TAPER_W) * t) * (1.0 + HP_GROW * f ** 1.5), 0.6 * dx)
    else:
        d_att = min(max(thr + 4.0, SLIM_DBZ[0]), SLIM_DBZ[1])
        dbz, wid = d_att - SLIM_TIP_DB * (1.0 - f), max(SLIM_WIDTH, 0.6 * dx) * (1.0 + 0.6 * f)
    if fill[0] > 0.0:
        g = np.clip((fill[0] - (hit - s)) / min(SHORT_RAMP, fill[0]), 0.0, 1.0)     # 0 on the hook, 1 inside the lobe
        g = g * g * (3.0 - 2.0 * g)
        lobe = fill[1] * (1.0 + SHORT_FLARE * np.clip(1.0 - (hit - s) / fill[0], 0.0, 1.0))
        dbz = dbz + g * np.maximum(min(max(thr + 10.0, SHORT_DBZ[0]), SHORT_DBZ[1]) - dbz, 0.0)
        wid = wid + g * np.maximum(lobe - wid, 0.0)
    if style == "wrapped" and len(px) >= 3 and wrap >= 0.02:     # the rain curtain on the hook's inner side
        # (WRAP_*), as much of it as has grown (``wrap``, HookGrowth: fainter until then)
        gx, gy = np.gradient(px), np.gradient(py)       # the path runs tip -> core: the hook's heading is against it
        gn = np.maximum(np.hypot(gx, gy), 1.0e-6)
        qx = (px + WRAP_OFF * cyc * gy / gn)[::WRAP_EVERY]
        qy = (py - WRAP_OFF * cyc * gx / gn)[::WRAP_EVERY]
        d_w = min(max(thr - 2.0, WRAP_DBZ[0]), WRAP_DBZ[1]) + 20.0 * math.log10(min(wrap, 1.0))
        px, py = np.concatenate([px, qx]), np.concatenate([py, qy])
        dbz = np.concatenate([dbz, np.full(len(qx), d_w)])
        wid = np.concatenate([wid, np.full(len(qx), max(WRAP_W, 1.5 * dx))])
    P = xp.asarray(np.stack([px, py, dbz, wid]).astype(np.float32))
    d = xp.sqrt((X[None] - P[0][:, None, None]) ** 2 + (Y[None] - P[1][:, None, None]) ** 2)
    d = xp.maximum(d - 0.3 * dx, 0.0)                 # flat across a cell: a diagonal band does not bead
    band = (P[2][:, None, None] - SLIM_EDGE_DB * (d / P[3][:, None, None]) ** 2).max(axis=0)
    if eye is not None:                                # the curl's weak-echo eye kept clear (hook_eye)
        band = xp.minimum(band, eye_cap(eye, X, Y, style, xp))
    return band


# Drawn hooks grow (the user, 2026-11-14: "don't make the hook adjustment mods appear so instantly, it is supposed
# to be gradually building like a natural thing").  Each circulation's hook has a growth g (0-1, HookGrowth): it
# rises over HOOK_GROW of model time while the circulation is strong enough for a hook, falls over HOOK_FADE once it
# is not, and the hook is built in the order a real one is (hook_stages): a faint appendage first, filling in; then
# it widens and its tip winds round into the curl (HP, stubby, rain-wrapped); then the core reaches down (a length
# set) and, last, the rain wraps round (rain-wrapped).  Turning the hooks on starts every one from nothing; a new
# style or length starts the new shape from a grown appendage (HOOK_RESTYLE), so nothing jumps.
HOOK_GROW = 900.0             # s of model time from nothing to the full hook
HOOK_FADE = 480.0             # s from the full hook to nothing, once the circulation is too weak
HOOK_MATCH = 5000.0           # m: the same circulation from one radar refresh to the next
HOOK_RESTYLE = 0.3            # a new style or length: every hook back to this, at most


def _s01(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def hook_stages(g: float) -> tuple:
    """How far each part of a hook grown to ``g`` (0-1) has come, 0-1 each: (the appendage, the style's shape --
    its width and curl --, the rain curtain, the core's lobe)."""
    return _s01(g / 0.35), _s01((g - 0.25) / 0.5), _s01((g - 0.55) / 0.45), _s01((g - 0.3) / 0.6)


class HookGrowth:
    """Each drawn hook's growth (see HOOK_GROW), from one radar refresh to the next: begin(t) once a refresh, grow()
    for each circulation drawn (the same one seen on a nest and on its parent grid counts once), end()."""

    def __init__(self):
        self.items = []               # [x, y, g, model time last seen]
        self.t, self.dt = None, 0.0

    def reset(self) -> None:
        self.items = []

    def restyle(self) -> None:
        for it in self.items:
            it[2] = min(it[2], HOOK_RESTYLE)

    def begin(self, t: float) -> None:
        if self.t is not None and t < self.t - 1.0:          # the run was taken back (a rollback): start over
            self.items = []
            self.t = None
        self.dt = 0.0 if self.t is None else t - self.t
        self.t = t

    def grow(self, x: float, y: float) -> float:
        """The growth of the hook on the circulation at world (x, y) m, advanced to this refresh."""
        best, bd = None, HOOK_MATCH
        for it in self.items:
            d = math.hypot(it[0] - x, it[1] - y)
            if d < bd:
                best, bd = it, d
        if best is None:
            best = [x, y, 0.0, self.t]
            self.items.append(best)
        elif best[3] != self.t:
            best[2] = min(best[2] + self.dt / HOOK_GROW, 1.0)
            best[3] = self.t
        best[0], best[1] = x, y
        return best[2]

    def end(self) -> None:
        for it in self.items:
            if it[3] != self.t:
                it[2] -= self.dt / HOOK_FADE
        self.items = [it for it in self.items if it[2] > 0.0 or it[3] == self.t]


def grown_band(path, X, Y, dx: float, xp=np, style: str = "slim", length: float = 0.0, cyc: float = 1.0,
               g: float = 1.0):
    """slim_hook_band for a hook of ``style`` grown to ``g`` (hook_stages; 1: the full hook): the slim appendage
    giving way to the style's wider, curling band as that grows in, the rain curtain and the core's lobe last."""
    _, st, wr, lb = hook_stages(g)
    fl, half = short_fill(path, length, style)
    fill = (fl * lb, half)
    slim = slim_hook_band(path, X, Y, dx, xp, "slim", fill, cyc)
    if style == "slim" or st <= 0.02:
        return slim
    shaped = slim_hook_band(hp_hook_path(path, cyc, style, turn=st), X, Y, dx, xp, style, fill, cyc, wrap=wr,
                            eye=hook_eye(path, cyc, style))
    return xp.maximum(slim + 20.0 * math.log10(max(1.0 - st, 1.0e-3)), shaped + 20.0 * math.log10(st))


# Hooks as the storm's own rain swirled round its circulation (the user, 2026-11-15, stepping through a run's frames:
# "FIX THE HOOK ARTIFACTS AND WEIRDNESS IN THEIR GENERATION ... MAKE IT AS NATURAL LOOKING AS POSSIBLE").  The drawn
# bands (slim_hook_path, hp_hook_path, slim_hook_band: kept for reference) were geometry laid over the echo: rings
# with an eye like a donut, a ring a few km off the tornado's debris when the band's route and the circulation
# disagreed, a 10 km oval where the rain curtain and the core's lobe met, a route found afresh each refresh so the
# shape jumped from frame to frame, and two curls where two circulations each got one.  A real hook is the rain of
# the storm's own core carried round the low-level mesocyclone by its winds (the RFD wrapping it round): the inner
# part turning faster than the outer, so the core's edge winds in to a curl.  So that is what is done, to the
# radar's picture only: below HOOK_TOP, round each strong circulation, the echo (Zh, Zv, rho_hv, dBZ: the core's own
# texture, brightness and dual-pol) is moved cyclonically by an angle SWIRL[style][0] x exp(-(r / R)^2) (R:
# SWIRL[style][1]; nothing past SWIRL_REACH x R), the storm's own shape deciding what the hook looks like -- and as
# the echo moves from refresh to refresh, so does the hook, smoothly.  HP and stubby hooks clear a small weak-echo
# eye at the centre (SWIRL_EYE_R, down to SWIRL[style][2] dBZ), rain-wrapped ones leave light rain in it.  A hook
# grows in as the circulation winds it up (HookGrowth: the angle from 0); a weaker circulation, or the user's
# strength under 1, turns it less (over 1, more, up to SWIRL_AMOUNT_MAX).  A length set shortens R.  One hook a
# storm: a circulation within SWIRL_SEP x R of a stronger one drawn is left to it.
SWIRL = {"slim": (1.8, 3500.0, None), "hp": (3.0, 4500.0, 18.0), "stubby": (3.0, 3200.0, 24.0),
         "wrapped": (3.4, 5200.0, 32.0), "classic": (5.5, 5500.0, None)}       # rad turned at the centre, R (m), the eye's dBZ (None: no eye)
SWIRL_EYE_R = 550.0               # m
# A heavier band (the user, of the classic hook: "make the band a bit more redder").  A hook's rain is big drops
# thrown out of the mesocyclone, as bright as the core; a model's rear-flank rain is 40-50 dBZ.  So the wound band's
# heavier echo is brightened: + BAND[style][0] dB in full at BAND[style][1] dBZ and over (none 10 dB under, so the
# light rain and the clear air stay as they are), up to BAND[style][2] dBZ at most, within the swirl (as its angle
# falls off), growing in with it.  Its ZDR and CC kept.
BAND = {"classic": (11.0, 40.0, 58.0)}


def band_boost(dbz, r, R: float, B: float, T: float, top: float, w: float = 1.0, xp=np):
    """dB the wound band's echo ``dbz`` at ``r`` m from the circulation is brightened by (see BAND)."""
    u = xp.clip((dbz - (T - 10.0)) / 10.0, 0.0, 1.0)
    wr = xp.exp(-(r / (1.3 * R)) ** 2) * xp.clip(1.0 - r / (SWIRL_REACH * R), 0.0, 1.0) ** 2
    return xp.minimum(w * wr * B * u * u * (3.0 - 2.0 * u), xp.maximum(top - dbz, 0.0))
SWIRL_AMOUNT_MAX = 1.5
SWIRL_SEP = 1.2
SWIRL_REACH = 2.5                 # x R: nothing moves past this
# The clear slot.  A model's rear-flank downdraft rains over a lobe 8-10 km wide behind the mesocyclone (its cold
# pool's rain: on a 500 m - 1 km grid the downdraft is broad and wet), where a real storm's dry RFD air evaporates
# the light rain and leaves a narrow band of heavy rain, the hook, with clear air on both sides.  So before the echo
# is swirled, the lighter rain round the circulation is thinned as dry air thins it, lightest first: echo under
# SLOT[style][0] dBZ loses SLOT[style][1] dB for each 10 dB it is under, SLOT[style][1] dB at most (weakened to a
# pocket of light rain inside the hook, not erased: the user liked the model's own hook with a green pocket in it) (within SLOT_R of the circulation; less further out,
# nothing past 2 SLOT_R), heavier echo is untouched -- the lobe's heavy spine is left as a
# defined pendant, and the swirl winds it and the cleared air into a hook and its slot.  Grows in with the hook.
# Rain-wrapped hooks keep their rain (None).
SLOT = {"slim": (48.0, 16.0), "hp": (46.0, 13.0), "stubby": (45.0, 12.0), "wrapped": None, "classic": None}
SLOT_SMOOTH = 600.0               # m: the slot follows the echo's shape this smooth, not its texture
SLOT_R = 4500.0                   # m: in full within this of the circulation, none past twice it


def slot_cut(dbz, r, T: float, K: float, w: float = 1.0, xp=np):
    """dB the echo ``dbz`` at ``r`` m from the circulation is thinned by (the clear slot, see SLOT)."""
    u = xp.clip(2.0 - r / SLOT_R, 0.0, 1.0)
    wr = u * u * (3.0 - 2.0 * u)
    return w * wr * K * xp.clip((T - dbz) / 10.0, 0.0, 1.0)


def swirl_angle(r, R: float, phi: float, xp=np):
    """The angle (rad, cyclonic) the echo at r m from the circulation is carried round."""
    w = xp.exp(-(r / R) ** 2) * xp.clip(1.0 - r / (SWIRL_REACH * R), 0.0, 1.0) ** 2
    return phi * w


def swirl_sources(X, Y, cx: float, cy: float, R: float, phi: float, cyc: float = 1.0, xp=np):
    """Where the echo now at (X, Y) (m) came from: (sx, sy) m, turned back against the swirl."""
    ex, ey = X - cx, Y - cy
    ang = -cyc * swirl_angle(xp.hypot(ex, ey), R, phi, xp)
    ca, sa = xp.cos(ang), xp.sin(ang)
    return cx + ex * ca - ey * sa, cy + ex * sa + ey * ca


def swirl_level(zh, zv, rz, dbz, co, wk: float, cap=None, eye_w: float = 0.0, xp=np, mapc=None):
    """One level of a window swirled: the sources ``co`` (rows, cols in cells), blended ``wk`` of the way in dB,
    the eye capped at ``cap`` (dBZ) ``eye_w`` of the way.  Returns (zh, zv, rz, dbz)."""
    new = [mapc(q, co, order=1, mode="nearest") for q in (zh, zv, rz)]
    D0 = 10.0 * xp.log10(xp.maximum(zh, 1.0e-3))
    D1 = 10.0 * xp.log10(xp.maximum(new[0], 1.0e-3))
    if cap is not None and eye_w > 0.0:
        D1 = D1 + eye_w * (xp.minimum(D1, cap) - D1)
    D = D0 + wk * (D1 - D0)                                  # blended in dB up to HOOK_TOP
    zh_new = xp.where((zh > 1.0e-3) | (new[0] > 1.0e-3), 10.0 ** (0.1 * D), zh).astype(xp.float32)
    zh_new = xp.where(zh_new > 1.0e-3, zh_new, 0.0).astype(xp.float32)
    # the moved echo's own ZDR and CC: Zv and rho Z keep its ratios to Zh, blended as Zh is
    rv0, rr0 = zv / xp.maximum(zh, 1.0e-6), rz / xp.maximum(zh, 1.0e-6)
    rv1, rr1 = new[1] / xp.maximum(new[0], 1.0e-6), new[2] / xp.maximum(new[0], 1.0e-6)
    rv0 = xp.where(zh > 1.0e-3, rv0, rv1)
    rr0 = xp.where(zh > 1.0e-3, rr0, rr1)
    rv1 = xp.where(new[0] > 1.0e-3, rv1, rv0)
    rr1 = xp.where(new[0] > 1.0e-3, rr1, rr0)
    zv_new = (zh_new * (rv0 + wk * (rv1 - rv0))).astype(xp.float32)
    rz_new = (zh_new * (rr0 + wk * (rr1 - rr0))).astype(xp.float32)
    dbz_new = xp.where(zh_new > 1.0e-3, 10.0 * xp.log10(xp.maximum(zh_new, 1.0e-3)), dbz).astype(xp.float32)
    return zh_new, zv_new, rz_new, dbz_new


def slim_hooks(f: "PatchRadarFields", env, amount: float = 1.0, style: str = "slim", length: float = 0.0,
               growth: "HookGrowth | None" = None) -> int:
    """A hook at each strong low-level circulation (see SLIM_VROT): the storm's own echo swirled round it (SWIRL),
    in Zh, Zv, rho_hv and f.dbz below HOOK_TOP, in place.  ``amount``: the user's strength (1: in full).
    ``style``: SWIRL's.  ``length``: a shorter hook (m, 0: the style's own).  ``growth``: each hook winding up over
    time (HookGrowth); none: every hook in full at once.  Returns how many were drawn."""
    import cupy as cp
    from cupyx.scipy import ndimage
    vrot, dx = f.vrot, f.dx
    if vrot is None or amount <= 0.0:
        return 0
    _, v1 = _hook_vrot(dx)
    lo, hi = SLIM_VROT[0] * v1, SLIM_VROT[1] * v1
    pk = ndimage.maximum_filter(vrot, size=max(3, int(round(4000.0 / dx)) | 1))
    m = max(3, int(round(2.0 * max(TVS_RADIUS, 2.5 * dx) / dx)) | 1)
    zh_lev = np.asarray(env.z_h)
    kw = min(int(np.searchsorted(zh_lev, 1000.0)), f.nz - 1)
    anchors = (vrot > lo) & (vrot >= pk) & (ndimage.maximum_filter(f.wc[kw], size=m) >= HOOK_UPDRAFT)
    if not bool(anchors.any()):
        return 0
    k1 = min(int(np.searchsorted(zh_lev, HOOK_TOP[1])), f.nz)
    if k1 <= 0:
        return 0
    wz = np.clip((HOOK_TOP[1] - zh_lev[:k1]) / (HOOK_TOP[1] - HOOK_TOP[0]), 0.0, 1.0)
    phi0, R, eye_db = SWIRL.get(style, SWIRL["slim"])
    if length > 0.0:
        R = min(R, max(2000.0, 0.8 * length))
    half = int(math.ceil(SWIRL_REACH * R / dx)) + 2
    jj, ii = cp.nonzero(anchors)
    order = cp.argsort(-vrot[jj, ii])[:SLIM_MAX]
    drawn, done = 0, []
    for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
        strength = min(1.0, (float(vrot[j, i]) - lo) / (hi - lo))
        a = strength * strength * (3.0 - 2.0 * strength)
        x, y = _peak_xy(vrot, j, i, f)                       # where find_tornadoes puts a tornado
        if any(math.hypot(x - px, y - py) < SWIRL_SEP * R for px, py in done):
            continue                                         # one hook a storm: the stronger circulation's
        g = growth.grow(x, y) if growth is not None else 1.0
        wound = a * _s01(g / 0.85)                           # how far it has wound up
        phi = phi0 * wound * min(amount, SWIRL_AMOUNT_MAX)
        if phi <= 0.02:
            continue
        done.append((x, y))
        slot = SLOT.get(style, SLOT["slim"])
        if slot is not None:                                 # the clear slot first: the swirl winds it in
            hs = int(math.ceil(2.0 * SLOT_R / dx)) + 1
            a0, a1, b0, b1 = max(j - hs, 0), min(j + hs + 1, f.ny), max(i - hs, 0), min(i + hs + 1, f.nx)
            ex = f.x0 + (cp.arange(b0, b1, dtype=cp.float32) + 0.5) * dx - x
            ey = f.y0 + (cp.arange(a0, a1, dtype=cp.float32) + 0.5) * dx - y
            rr = cp.hypot(ex[None, :], ey[:, None])
            ws = wound * min(amount, 1.0)
            for k in range(k1):
                if wz[k] <= 0.0:
                    continue
                z0 = f.zh[k, a0:a1, b0:b1]
                ds = ndimage.gaussian_filter(10.0 * cp.log10(cp.maximum(z0, 1.0e-2)), max(SLOT_SMOOTH / dx, 0.7))
                cut = slot_cut(ds, rr, slot[0], slot[1], ws * float(wz[k]), cp)   # by the echo's broad shape
                fac = (10.0 ** (-0.1 * cut)).astype(cp.float32)
                zn = z0 * fac
                keep = zn > 1.0e-3
                fac = cp.where(keep, fac, 0.0).astype(cp.float32)
                f.zh[k, a0:a1, b0:b1] = z0 * fac
                f.zv[k, a0:a1, b0:b1] *= fac                 # its ZDR and CC kept
                f.rz[k, a0:a1, b0:b1] *= fac
                d_ = f.dbz[k, a0:a1, b0:b1]
                f.dbz[k, a0:a1, b0:b1] = cp.where(z0 > 1.0e-3, cp.where(keep, d_ - cut, -35.0), d_)
        a0, a1, b0, b1 = max(j - half, 0), min(j + half + 1, f.ny), max(i - half, 0), min(i + half + 1, f.nx)
        X = (cp.arange(b1 - b0, dtype=cp.float32) * dx)[None, :]
        Y = (cp.arange(a1 - a0, dtype=cp.float32) * dx)[:, None]
        X, Y = cp.broadcast_arrays(X, Y)
        cx, cy = x - (f.x0 + (b0 + 0.5) * dx), y - (f.y0 + (a0 + 0.5) * dx)
        sx, sy = swirl_sources(X, Y, cx, cy, R, phi, f.cyc, cp)
        co = cp.stack([sy / dx, sx / dx])
        cap = None
        if eye_db is not None:                               # the weak-echo eye, clearing as the curl winds up
            cap = eye_db + 30.0 * (cp.hypot(X - cx, Y - cy) / SWIRL_EYE_R) ** 4
        for k in range(k1):
            if wz[k] <= 0.0:
                continue
            out = swirl_level(f.zh[k, a0:a1, b0:b1], f.zv[k, a0:a1, b0:b1], f.rz[k, a0:a1, b0:b1],
                              f.dbz[k, a0:a1, b0:b1], co, float(wz[k]), cap, wound, cp, ndimage.map_coordinates)
            band = BAND.get(style)
            if band is not None:                             # the wound band, as heavy as a real hook's
                d1 = 10.0 * cp.log10(cp.maximum(out[0], 1.0e-3))
                up = band_boost(d1, cp.hypot(X - cx, Y - cy), R, band[0], band[1], band[2],
                                wound * min(amount, 1.0) * float(wz[k]), cp)
                up = cp.where(out[0] > 1.0e-3, up, 0.0)
                fac = (10.0 ** (0.1 * up)).astype(cp.float32)
                out = (out[0] * fac, out[1] * fac, out[2] * fac, (out[3] + up).astype(cp.float32))
            f.zh[k, a0:a1, b0:b1], f.zv[k, a0:a1, b0:b1], f.rz[k, a0:a1, b0:b1], f.dbz[k, a0:a1, b0:b1] = out
        drawn += 1
    return drawn


def sharpen_echo(f: "PatchRadarFields") -> None:
    """Crisper echo edges at every height (see SHARPEN); never echo where there was none."""
    import cupy as cp
    from cupyx.scipy import ndimage
    dxs = [x for x, _, _ in SHARPEN]
    amount = float(np.interp(f.dx, dxs, [a for _, a, _ in SHARPEN]))
    sigma = float(np.interp(f.dx, dxs, [s for _, _, s in SHARPEN]))
    size = 5 if f.dx >= SHARPEN_WIDE_DX else 3
    D = 10.0 * cp.log10(cp.maximum(f.zh, 1.0e-3))
    G = ndimage.gaussian_filter(D, sigma=(0.0, sigma, sigma))
    lo = ndimage.minimum_filter(D, size=(1, size, size))
    hi = ndimage.maximum_filter(D, size=(1, size, size))
    D2 = cp.clip(D + amount * (D - G), lo, hi)
    del G, lo, hi
    keep = f.zh > 1.0e-3
    _rescale(f, f.nz, cp.where(keep, 10.0 ** (0.1 * D2), 0.0).astype(cp.float32))


DEBRIS_DX = 125.0               # m: the debris' own grid (half a gate), whatever the model's


@dataclass
class DebrisGrid:
    """One tornado's debris on its own fine grid (DEBRIS_DX), on the model's levels from the ground up: ``a`` is
    (levels, ny, nx, 4): its linear Z, the share of the rain's echo it takes over, and its Zv and rho_hv sqrt(Zh Zv)
    per unit of Z.  sample_sweep adds it to the echo at each gate (apply_debris); x0, y0: its corner (world m)."""
    x0: float
    y0: float
    nx: int
    ny: int
    a: object
    dx: float = DEBRIS_DX


def _noise(u, v, seed: int):
    """Smooth random 0..1 at (u, v) (cupy arrays), its features about 1 across, repeating every 64."""
    import cupy as cp
    lat = cp.asarray(np.random.RandomState(seed & 0x7FFFFFFF).random_sample((64, 64)), cp.float32)
    iu, iv = cp.floor(u), cp.floor(v)
    fu, fv = u - iu, v - iv
    fu, fv = fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv)
    i, j = iu.astype(cp.int32) % 64, iv.astype(cp.int32) % 64
    i1, j1 = (i + 1) % 64, (j + 1) % 64
    return ((lat[j, i] * (1.0 - fu) + lat[j, i1] * fu) * (1.0 - fv)
            + (lat[j1, i] * (1.0 - fu) + lat[j1, i1] * fu) * fv)


# The debris' shape (the user, 2026-12-27: "it's pretty much a square placed instead of a randomized shapes real CC
# drops have").  The ball was painted on the model's grid: 1-4 cells of 500-1000 m, a square block at the gates.  It is
# now on its own grid, and a tornado's own shape: stretched along an axis, a few lobes, its outline bent and frayed by
# noise, denser and thinner patches inside.  The shape is the tornado's (Tornado.shape), so it stays recognisable from
# scan to scan while it turns with the circulation and its details change over DEBRIS_CHANGE.
DEBRIS_CHANGE = 240.0           # s
DEBRIS_TURN = (900.0, 2400.0)   # s for the shape to turn once
DEBRIS_LOBES = (0.28, 0.26, 0.20, 0.14)   # the most the outline's 2-, 3-, 4- and 5-fold lobes add to its radius


def _debris_shape(c, ex, ey, t: float, cyc: float, size: float):
    """(warped distance from tornado ``c``, its patchiness 0..1) at offsets ex, ey (m): a circle of radius R in the
    warped distance is the ball's irregular outline.  ``size``: the ball's radius (m), which its details scale with."""
    import cupy as cp
    rs = np.random.RandomState(c.shape & 0x7FFFFFFF)
    turn = cyc * 2.0 * math.pi * t / rs.uniform(*DEBRIS_TURN)
    ca, sa = math.cos(turn), math.sin(turn)
    x, y = ex * ca + ey * sa, -ex * sa + ey * ca                    # turning with the circulation (cyclonic)
    k, w = int(t // DEBRIS_CHANGE), (t % DEBRIS_CHANGE) / DEBRIS_CHANGE
    w = w * w * (3.0 - 2.0 * w)

    def noise(scale, n):
        a, b = (_noise(x / scale + 32.0, y / scale + 32.0, c.shape * 31 + 977 * n + 7919 * q) for q in (k, k + 1))
        return a * (1.0 - w) + b * w

    big, fine = 0.9 * size, max(0.4 * size, 2.0 * DEBRIS_DX)
    x = x + 1.5 * size * (noise(big, 1) - 0.5) + 1.1 * size * (noise(fine, 2) - 0.5)
    y = y + 1.5 * size * (noise(big, 3) - 0.5) + 1.1 * size * (noise(fine, 4) - 0.5)
    long = rs.uniform(1.05, 1.5)
    x, y = x / long, y * long                                        # stretched along an axis
    th = cp.arctan2(y, x)
    lobes = 1.0
    for m, most in enumerate(DEBRIS_LOBES, 2):
        lobes = lobes + most * rs.uniform(0.35, 1.0) * cp.cos(m * th + rs.uniform(0.0, 2.0 * math.pi))
    return cp.hypot(x, y) / lobes, noise(1.6 * fine, 5)


def add_debris(f: "PatchRadarFields", env) -> bool:
    """The tornadoes' sub-grid winds (TVS couplets: f.tornadoes for sample_sweep) and their debris (f.debris, one
    DebrisGrid each), from f.clouds (TornadoTracker's tornadoes, or this patch's found ones fully grown).  True when
    there is debris."""
    dx = f.dx
    x1, y1 = f.x0 + f.nx * dx, f.y0 + f.ny * dx
    inside = lambda c, m=0.0: f.x0 - m <= c.x <= x1 + m and f.y0 - m <= c.y <= y1 + m     # noqa: E731
    # a grid that resolves its tornadoes (VORTEX_DX: nests, the tornado zoom) gets no sub-grid couplet: its
    # velocities are the model's own winds only (the user, 2026-11-10)
    tors = ([] if dx <= VORTEX_DX else
            [c for c in f.clouds if c.ve is not None and c.aw > 0.02 and inside(c)])
    if tors:
        f.tornadoes, f.tornado_winds = tornado_winds(f, tors, env.z_h)
    f.debris = []
    for c in f.clouds:
        # a ball eases out as its tornado weakens (debris_vis), where it was dropped at a strength threshold
        vis = debris_vis(max(c.s, c.a), strength(DEBRIS_STRONG))
        ball = c.g > 0.0 and c.a > 0.004 and vis > 0.003 and inside(c, 4000.0)
        thrown = c.ej > 0.02 and inside(c, EJECT_LEN[1] + 5000.0)
        if ball or thrown:
            d = _debris_grid(f, env, c, c.g * vis if ball else 0.0, thrown)
            if d is not None:
                f.debris.append(d)
    return bool(f.debris)


def _debris_grid(f: "PatchRadarFields", env, c, ge: float, thrown: bool) -> "DebrisGrid | None":
    """Tornado ``c``'s debris: the ball on it, built up to ``ge`` (0..1; 0: none), and what it has thrown out."""
    import cupy as cp
    z_h = np.asarray(env.z_h, np.float64)
    t = float(getattr(env, "clock", 0.0))
    lean = _debris_tilt(f, c)                                        # (east, north, m at most) or None
    # the box it all fits in, on this patch
    pts = []
    if ge > 0.0:
        far = lean[2] if lean else 0.0
        for ox, oy in ((0.0, 0.0), (lean[0] * far, lean[1] * far) if lean else (0.0, 0.0)):
            pts += [(c.x + ox - DEBRIS_REACH, c.y + oy - DEBRIS_REACH), (c.x + ox + DEBRIS_REACH, c.y + oy + DEBRIS_REACH)]
    flow = _debris_flow(f, c, z_h) if thrown else None
    if thrown:
        L = EJECT_LEN[0] + (EJECT_LEN[1] - EJECT_LEN[0]) * min(c.ej, 1.0)
        wide = 2.2 * (900.0 + 0.45 * L)
        for a, b in ((-1500.0, -2500.0), (-1500.0, 2500.0), (L, -wide), (L, wide)):
            pts.append((c.x + a * flow[0] - b * flow[1], c.y + a * flow[1] + b * flow[0]))
    P = np.array(pts)
    lo = np.maximum(P.min(axis=0), (f.x0, f.y0))
    hi = np.minimum(P.max(axis=0), (f.x0 + f.nx * f.dx, f.y0 + f.ny * f.dx))
    nx, ny = (int(math.ceil(v / DEBRIS_DX)) + 1 for v in hi - lo)
    if min(hi - lo) <= 0.0:
        return None
    x0, y0 = float(lo[0]), float(lo[1])
    X = x0 + (cp.arange(nx, dtype=cp.float32) + 0.5) * DEBRIS_DX
    Y = y0 + (cp.arange(ny, dtype=cp.float32) + 0.5) * DEBRIS_DX
    ex, ey = cp.broadcast_to(X[None, :] - c.x, (ny, nx)), cp.broadcast_to(Y[:, None] - c.y, (ny, nx))
    ground, dry = _debris_ground(env, x0, y0, nx, ny)
    rs = cp.random.RandomState((c.shape ^ int(t) * 7919) & 0x7FFFFFFF)
    parts = []
    if ge > 0.0:
        parts.append(_debris_ball(f, c, ge, t, ex, ey, ground, dry, z_h, lean, rs))
    if thrown:
        parts.append(_debris_thrown(c, t, float(getattr(f, "cyc", 1.0)), flow, ex, ey, dry, z_h, rs))
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    kt = max(p[0].shape[0] for p in parts)
    a = cp.zeros((kt, ny, nx, 4), cp.float32)
    keep, weight = cp.ones((kt, ny, nx), cp.float32), cp.full((kt, ny, nx), 1.0e-6, cp.float32)
    a[..., 2:] = 1.0e-6
    for z, share, izdr, rho in parts:
        n = z.shape[0]
        w = z + share * 1.0e5                                        # what each part puts in the beam
        a[:n, ..., 0] += z
        keep[:n] *= 1.0 - share
        a[:n, ..., 2] += w * izdr
        a[:n, ..., 3] += w * rho * cp.sqrt(izdr)
        weight[:n] += w
    a[..., 1] = 1.0 - keep
    a[..., 2:] /= weight[..., None]
    return DebrisGrid(x0, y0, nx, ny, a)


def _debris_ground(env, x0: float, y0: float, nx: int, ny: int) -> tuple:
    """(what there is to loft, 0..1.6; 0 over open water and 1 elsewhere) on a debris grid: the land cover, and the
    towns on top.  The land cover's ~1 km squares are smoothed, or they would show in the echo."""
    import cupy as cp
    from cupyx.scipy import ndimage
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * DEBRIS_DX, y0 + (np.arange(ny) + 0.5) * DEBRIS_DX)
    box, dry = np.full(X.shape, 0.5, np.float32), None
    lc, latlon = getattr(env, "landcover", None), getattr(env, "latlon", None)
    if lc is not None and latlon is not None:
        at = latlon(X, Y)
        box = lc.debris_load(*at).astype(np.float32)
        wet = lc.category(*at) == WATER
        if wet.any():
            dry = cp.asarray(~wet, cp.float32)
            dry = ndimage.gaussian_filter(ndimage.minimum_filter(dry, size=5), 250.0 / DEBRIS_DX, mode="nearest")
            dry = dry * cp.asarray(~wet, cp.float32)
        box = cp.asnumpy(ndimage.gaussian_filter(cp.asarray(box), 400.0 / DEBRIS_DX, mode="nearest"))
    towns = getattr(env, "towns", None)
    if towns is not None and len(towns):
        near = towns[(towns[:, 0] > X.min() - 2e4) & (towns[:, 0] < X.max() + 2e4)
                     & (towns[:, 1] > Y.min() - 2e4) & (towns[:, 1] < Y.max() + 2e4)]
        for tx, ty, pop in near:
            rad = max(400.0, 800.0 * (float(pop) / 1000.0) ** 0.4)       # town radius: 1 k -> 0.8 km, 100 k -> 5 km
            dens = min(1.0, math.log10(max(float(pop), 10.0)) / 5.0)
            box = box + dens * np.exp(-((X - tx) ** 2 + (Y - ty) ** 2) / (rad * rad))
    return cp.asarray(np.minimum(box, 1.6), cp.float32), dry if dry is not None else cp.ones((ny, nx), cp.float32)


def _debris_ball(f, c, ge: float, t: float, ex, ey, avail, dry, z_h, lean, rs) -> tuple:
    """The debris ball: on the tornado (its couplet, the hook's tip), strongest there and fading outward, sized by
    the tornado -- ~1.5 km across for an EF2, ~2 km for a violent one, its lobes no farther than DEBRIS_REACH -- from half that
    size as it builds up (ge).  (Z, share of the rain's echo, 1 / ZDR, rho_hv), each (levels, ny, nx)."""
    import cupy as cp
    k = 0.5 + 0.5 * ge
    rp, sg = (DEBRIS_R[0] + DEBRIS_R[1] * c.a) * k, (DEBRIS_EDGE[0] + DEBRIS_EDGE[1] * c.a) * k
    rw, patchy = _debris_shape(c, ex, ey, t, float(getattr(f, "cyc", 1.0)), rp + sg)
    fp = cp.exp(-cp.maximum(rw - rp, 0.0) ** 2 / (2.0 * sg * sg))      # its footprint, 1 on its plateau
    fp = fp * cp.clip((DEBRIS_MAX_R - rw) / 300.0, 0.0, 1.0) * cp.clip((DEBRIS_REACH - cp.hypot(ex, ey)) / 400.0, 0.0, 1.0)
    s = c.a * fp * (0.6 + 0.8 * patchy)
    # the share of the rain echo its debris takes over, up to the tornado's full-strength top
    share = ((DEBRIS_CLEAR[0] + DEBRIS_CLEAR[1] * min(c.a / DEBRIS_CLEAR[2], 1.0)) * min(max(ge, 0.0), 1.0)
             * fp * (0.6 + 0.4 * patchy) * dry)
    top = 1000.0 + 2000.0 * c.a
    # in proportion to the tornado, the ground scaling it by about +-40% (forest 1, crops 0.8, water
    # 0.6, a town up to 1.3): ~45 dBZ for an EF0-1, 50-55 dBZ and CC 0.6-0.8 for an EF2-3, 65-70 dBZ and
    # CC ~0.35 for a violent one over forest or town (Bodine et al. 2013) -- a few dB over the hook's
    # brightened tip (connect_hooks) from EF1 up, so the ball shows in it
    load = cp.minimum((0.15 + 0.85 * s) * (0.55 + 0.45 * avail / 0.95), 1.0)
    # the echo fading to nothing at the ball's edge (by the footprint, not the strength, which took 7 dB off a weak
    # tornado's whole ball), and building up evenly in dB from DEBRIS_DB below full (debris_built)
    grow = cp.clip(fp / 0.25, 0.0, 1.0)
    z0 = debris_built(ge) * grow * grow * (3.0 - 2.0 * grow) * 10.0 ** (0.1 * (45.0 + 23.0 * load)) * dry
    # lofted higher by stronger winds, over time: ~2 km for an EF1-2, ~4 km for an EF3, ~7 km for a violent
    # tornado (observed TDS tops: 2-3 km for weak tornadoes, 6-9 km for EF4-5; Van Den Broeke & Jauernic 2014)
    depth = 500.0 + DEBRIS_DEPTH * cp.minimum(s, 1.0) ** 1.4 * ge
    # the tornado's core: rain flung out, debris in its place (DEBRIS_CLEAR), up to its full-strength top
    # and tapering out by twice that.  The debris echo there is at least the rain it displaced (apply_debris), so the
    # ball is never a hole in the hook's tip; where the debris outshines the rain (strong tornadoes) the
    # ball stands out above the tip and its CC drops to the debris' own
    reach = max(3.0 * float(depth.max()), 2.0 * top)
    kt = max(1, min(int(np.searchsorted(z_h, min(reach, DEBRIS_TOP))) + 1, len(z_h)))
    zk = cp.asarray(z_h[:kt], cp.float32)[:, None, None]
    up = cp.clip(zk / DEBRIS_TOP, 0.0, 1.0)                           # 0 at the ground, 1 at 45 kft
    top_fade = cp.clip((DEBRIS_TOP - zk) / 1500.0, 0.0, 1.0)
    zd = z0[None] * cp.exp(-zk / depth[None]) * top_fade
    # the rain the debris displaces: less of it higher up, where the lofted debris thins out
    cl = share[None] * cp.clip(2.0 - zk / top, 0.0, 1.0) * (1.0 - 0.6 * up) * top_fade
    # the debris' own polarimetry from its size (DEBRIS_SIZE): big, irregular, tumbling pieces scatter as Mie
    # particles, so the bigger they are against the wavelength the less their H and V echoes correlate and the more
    # their ZDR scatters about a little below 0; the heaviest loads loft the biggest pieces, which stay low while
    # leaves and insulation go up high
    big = DEBRIS_SIZE[0] + (DEBRIS_SIZE[1] - DEBRIS_SIZE[0]) * load[None]
    size = DEBRIS_SIZE_TOP + (big - DEBRIS_SIZE_TOP) * cp.exp(-zk / DEBRIS_SIZE_H)
    mie = 1.0 - cp.exp(-math.pi * size / LAMBDA_S / DEBRIS_MIE_X)
    zdr_db = -0.3 * mie + (0.6 + 1.6 * mie) * cp.clip(rs.standard_normal(zd.shape, dtype=cp.float32), -2.5, 2.5)
    rho = cp.clip(DEBRIS_RHO[1] - (DEBRIS_RHO[1] - DEBRIS_RHO[0]) * mie
                  + 0.05 * rs.standard_normal(zd.shape, dtype=cp.float32), 0.12, 0.95)
    # sparser debris aloft: the CC drop gets shallower with height, nearly gone by 45 kft
    rho = rho + (DEBRIS_RHO_TOP - rho) * up ** 1.2
    # the column leans into the storm's updraft as it rises, as real debris columns do (DEBRIS_TILT)
    if lean is not None:
        off = [min(lean[2], DEBRIS_TILT * max(float(z) - DEBRIS_TILT_BASE, 0.0)) / DEBRIS_DX for z in z_h[:kt]]
        tilt = [(lean[1] * q, lean[0] * q) for q in off]
        zd, cl, rho = _shift_levels(zd, tilt), _shift_levels(cl, tilt), _shift_levels(rho, tilt, fill=0.9)
    return zd, cl, 10.0 ** (-0.1 * zdr_db), rho


# A debris column is not upright: the tornado's parent updraft lifts and carries the debris, so the TDS
# leans into the updraft with height (a few km over its top in strong tornadoes).  Each level of the
# column shifts toward the strongest updraft at ~3 km within DEBRIS_TILT_REACH of the strongest tornado,
# DEBRIS_TILT km per km of height, never past the updraft itself.
DEBRIS_TILT = 0.6               # horizontal km per km of height (~30 degrees off vertical)
DEBRIS_TILT_REACH = 10000.0     # m: where the updraft is looked for
DEBRIS_TILT_W = 5.0             # m/s at ~3 km: weaker, and the column stays upright


# The ball on the hook's tip (the user, 2026-11-13: "some of them don't attach correctly to the hook tips").  Three
# things put a ball beside its hook: (1) a tornado is placed on its own detection's peak -- the lowest level's
# vorticity where the grid resolves a core, else the disc-mean rotation, joined within 2 km of the stronger one
# (_merge_tornadoes) -- while the hook's tip (the hook physics' mesocyclone, slim_hooks) is on the low-level
# rotation's peak, up to a cell or two away; (2) a lost tornado's debris drifts on at its last motion (a speed
# worked out from a peak that hops between cells) for the minutes it takes to fall out, away from the hook that
# stays with its mesocyclone; (3) the column leaned toward the updraft from the ground up (DEBRIS_TILT), so a
# beam 1-1.5 km up -- the lowest tilt 80-120 km out -- saw the ball 0.6-0.9 km off the tip.  So each tornado's
# winds and debris are put on the nearest low-level circulation centre (circulation_centres: the hooks' own
# anchors) within DEBRIS_SNAP, on grids that do not resolve the tornado, and the column stands upright up to
# DEBRIS_TILT_BASE, leaning only above it.  A tornado with no such centre near it stays where the tracker has it.
DEBRIS_SNAP = 2500.0            # m
DEBRIS_TILT_BASE = 1500.0       # m


def circulation_centres(f: "PatchRadarFields", env) -> list:
    """[(x, y, vrot)] of the patch's low-level circulation centres, strongest first: the hooks' anchors
    (connect_hooks, slim_hooks, meso._candidates) -- low-level rotation of _hook_vrot's onset or more, a 4 km
    local maximum, an updraft of HOOK_UPDRAFT at ~1 km beside it."""
    import cupy as cp
    from cupyx.scipy import ndimage
    vrot, dx = f.vrot, f.dx
    if vrot is None:
        return []
    v0, _ = _hook_vrot(dx)
    pk = ndimage.maximum_filter(vrot, size=max(3, int(round(4000.0 / dx)) | 1))
    m = max(3, int(round(2.0 * max(TVS_RADIUS, 2.5 * dx) / dx)) | 1)
    kw = min(int(np.searchsorted(np.asarray(env.z_h), 1000.0)), f.nz - 1)
    anchors = (vrot >= v0) & (vrot >= pk) & (ndimage.maximum_filter(f.wc[kw], size=m) >= HOOK_UPDRAFT)
    if not bool(anchors.any()):
        return []
    jj, ii = cp.nonzero(anchors)
    order = cp.argsort(-vrot[jj, ii])[:16]
    out = []
    for j, i in zip(cp.asnumpy(jj[order]).tolist(), cp.asnumpy(ii[order]).tolist()):
        x, y = _peak_xy(vrot, j, i, f)
        out.append((x, y, float(vrot[j, i])))
    return out


def snap_debris(f: "PatchRadarFields", env, tors: list) -> list:
    """``tors`` with each tornado on this patch moved (a copy: the tracker's own are left alone) onto the nearest
    circulation centre within DEBRIS_SNAP (see above); the others as they are."""
    if not tors or f.vrot is None or f.dx <= VORTEX_DX:
        return tors
    x1, y1 = f.x0 + f.nx * f.dx, f.y0 + f.ny * f.dx
    here = [c for c in tors if f.x0 <= c.x <= x1 and f.y0 <= c.y <= y1]
    if not here:
        return tors
    cen = circulation_centres(f, env)
    if not cen:
        return tors
    out = []
    for c in tors:
        best, bd = None, DEBRIS_SNAP
        if any(c is h for h in here):
            for x, y, _ in cen:
                d = math.hypot(x - c.x, y - c.y)
                if d <= bd:
                    best, bd = (x, y), d
        out.append(c if best is None or bd < 1.0 else replace(c, x=best[0], y=best[1]))
    return out


def _debris_tilt(f: "PatchRadarFields", c) -> tuple | None:
    """Which way tornado ``c``'s debris leans, toward the updraft: (east, north, the most it moves, m), or None."""
    import cupy as cp
    dx = f.dx
    k3 = min(int(np.searchsorted(cp.asnumpy(cp.asarray(f.z_h)), 3000.0)), f.nz - 1)
    i, j = int((c.x - f.x0) / dx), int((c.y - f.y0) / dx)
    n = int(DEBRIS_TILT_REACH / dx)
    j0, i0 = max(j - n, 0), max(i - n, 0)
    w = f.wc[k3][j0:max(j + n + 1, 0), i0:max(i + n + 1, 0)]
    if w.size == 0 or float(w.max()) < DEBRIS_TILT_W:
        return None
    jj, ii = np.unravel_index(int(cp.argmax(w)), w.shape)
    ux, uy = f.x0 + (i0 + ii + 0.5) * dx, f.y0 + (j0 + jj + 0.5) * dx
    d = math.hypot(ux - c.x, uy - c.y)
    return None if d < dx else ((ux - c.x) / d, (uy - c.y) / d, d)


def _shift_levels(a, tilt: list, fill: float = 0.0):
    """Each level of ``a`` (levels, ny, nx) moved by its (y, x) offset in cells (linear, sub-cell)."""
    import cupy as cp
    from cupyx.scipy import ndimage
    out = cp.empty_like(a)
    for k, (oy, ox) in enumerate(tilt[:a.shape[0]]):
        out[k] = a[k] if abs(oy) + abs(ox) < 0.05 else ndimage.shift(a[k], (oy, ox), order=1, mode="constant", cval=fill)
    return out


# Debris ejection (the loops of strong, long-lived tornadoes: KGWX, KICT, KPAH 2021-12-11): besides the ball on
# the tornado, debris it has lofted is thrown out and carried off by the storm-relative wind, so a ragged area
# of lowered CC (0.4-0.85, speckled) grows round the tornado's rear and left -- a few km after ~10 min, 10-15 km
# after half an hour -- and fades over ~15 min once the tornado weakens or ends.  Light debris mixed into the
# hook's rain: the CC drop shows where it rivals the rain's echo, ZDR noisy about 0.
EJECT_MIN = 0.3               # debris strength (a) from which a tornado throws debris out (about EF2-3)
EJECT_BUILD = 1500.0          # s of such a tornado for the full spread
EJECT_FALL = 900.0            # s: ... and for it to fall out once it stops
EJECT_LEN = (2500.0, 14000.0) # m downstream (storm-relative) of the tornado: barely started .. full
EJECT_DBZ = (32.0, 48.0)      # dBZ of the thrown-out debris: far edge .. next to the tornado
EJECT_CLEAR = 0.6             # the share of the rain echo it takes over where thickest (as DEBRIS_CLEAR)
EJECT_TOP = (1200.0, 3000.0)  # m: how high it is spread, weakest .. strongest


WATER = 17                    # land-cover category of open water: no debris lofted from it, none shown over it


def _debris_flow(f: "PatchRadarFields", c, z_h) -> tuple:
    """(east, north, m/s) of the air the thrown-out debris rides: the model's own ~1.5 km wind round tornado ``c``,
    relative to the tornado; straight behind it where there is next to none."""
    k15 = min(int(np.searchsorted(z_h, 1500.0)), f.nz - 1)
    n = max(1, int(round(8000.0 / f.dx)))
    i, j = (min(max(int(v), 0), m - 1) for v, m in (((c.x - f.x0) / f.dx, f.nx), ((c.y - f.y0) / f.dx, f.ny)))
    box = (slice(max(j - n, 0), j + n + 1), slice(max(i - n, 0), i + n + 1))
    u, v = float(f.uc[k15][box].mean()) - c.vx, float(f.vc[k15][box].mean()) - c.vy
    sp = math.hypot(u, v)
    if sp > 1.0:
        return u / sp, v / sp, sp
    sp = max(math.hypot(c.vx, c.vy), 1.0e-3)
    return (-c.vx / sp, -c.vy / sp, sp) if sp > 1.0e-2 else (-1.0, 0.0, 0.0)


def _debris_thrown(c, t: float, cyc: float, flow: tuple, ex, ey, dry, z_h, rs) -> tuple:
    """The debris a strong, long-lived tornado has thrown out (c.ej > 0), as _debris_ball gives its own."""
    import cupy as cp
    ux, uy, sp = flow
    e = min(c.ej, 1.0)
    L = EJECT_LEN[0] + (EJECT_LEN[1] - EJECT_LEN[0]) * e
    along, cross = ex * ux + ey * uy, -ex * uy + ey * ux
    q = cp.clip(along / L, 0.0, 1.0)
    # a bent, wandering plume with a frayed end, carried along by the wind; never the same twice
    one = np.random.RandomState((c.shape + 101) & 0x7FFFFFFF)
    drift = along - 0.5 * sp * t
    n = lambda a, b, k: _noise(a + 7.0, b + 7.0, c.shape * 17 + k)      # noqa: E731
    cross = cross - cyc * one.uniform(0.02, 0.22) * L * q * q + 1800.0 * q * (n(drift / 3500.0, cross * 0.0, 1) - 0.5)
    end = L * (0.65 + 0.7 * n(cross / 1300.0, along * 0.0 + t / 600.0, 2))
    width = (900.0 + 0.45 * cp.maximum(along, 0.0)) * (0.6 + 0.8 * n(drift / 2200.0, cp.sign(cross) * 3.0, 3))    # it fans out as it goes
    lat = cp.exp(-0.5 * (cross / width) ** 2)
    reach = cp.clip((along + 1500.0) / 1500.0, 0.0, 1.0) * cp.clip((end - along) / (0.3 * L), 0.0, 1.0)
    # streamers along the wind and clusters, not a smooth plume
    clump = 0.5 * n(drift / 2600.0, cross / 650.0, 4) + 0.3 * n(drift / 900.0, cross / 900.0, 5) + 0.2 * n(drift / 350.0, cross / 350.0, 6)
    clump = cp.clip((clump - 0.46) / 0.20, 0.0, 1.0) * (0.4 + 1.2 * n(drift / 300.0, cross / 300.0, 7))
    top = EJECT_TOP[0] + (EJECT_TOP[1] - EJECT_TOP[0]) * min(c.a, 1.0)
    kt = min(int(np.searchsorted(z_h, EJECT_TOP[1] * 1.5)) + 1, len(z_h))
    zk = cp.asarray(z_h[:kt], cp.float32)[:, None, None]
    vert = cp.clip((top * (1.0 - 0.4 * q[None]) - zk) / (0.4 * top), 0.0, 1.0)
    dbz = EJECT_DBZ[0] + (EJECT_DBZ[1] - EJECT_DBZ[0]) * (1.0 - q) * (0.6 + 0.4 * e)
    z = (10.0 ** (0.1 * dbz) * lat * reach * e * clump * dry)[None] * vert
    # debris mixed through heavy rain still lowers CC: where it is thick it takes over part of the rain's echo
    share = cp.clip(z / 10.0 ** (0.1 * EJECT_DBZ[1]), 0.0, 1.0) * EJECT_CLEAR
    izdr = 10.0 ** (-0.1 * cp.clip(1.2 * rs.standard_normal(z.shape, dtype=cp.float32), -3.0, 3.0))
    rho = cp.clip(0.70 + 0.12 * rs.standard_normal(z.shape, dtype=cp.float32), 0.3, 0.88)
    return z, share, izdr, rho


# --------------------------------------------------------------- clear air
# The clear air's own wind: what the contamination layer's insects carry (add_contamination).  The
# beam's radial wind is weighted through the boundary layer by clear_air_z's profile -- the model's
# winds inside patches (sample_sweep, acc[..., 8:10]), the sounding's elsewhere (_clear_air_outside).
# Its echo is add_contamination's (RadarPainter's layer), not this profile's.
CLEAR_AIR_DBZ = 5.0
CLEAR_AIR_TOP = 1500.0           # m above ground
CLEAR_AIR_SPECKLE = 0.004        # fraction of empty gates that show noise speckle (x clear_air)


def clear_air_z0(radar: Radar) -> float:
    a = max(float(radar.clear_air), 0.0)
    return a * 10.0 ** (0.1 * CLEAR_AIR_DBZ) if a > 0 else 0.0


def clear_air_z(z0: float, top: float, h, x, y, xp):
    """sample_sweep's clear_air(), array version: linear Z at heights h (m AGL), world (x, y)."""
    a = xp.clip((h - 0.4 * top) / (0.6 * top), 0.0, 1.0)
    b = xp.clip((h - top) / 600.0, 0.0, 1.0)
    db = (-20.0 * a * a * (3.0 - 2.0 * a) - 15.0 * b * b * (3.0 - 2.0 * b)
          + 3.0 * (0.6 * xp.sin(x * 2.7318e-4 + 1.3) * xp.sin(y * 2.0268e-4 + 0.4)
                   + 0.4 * xp.sin((x + y) * 5.7120e-4 + 2.1)))
    return xp.where((h >= 0.0) & (h <= top + 600.0), z0 * 10.0 ** (0.1 * db), 0.0)


def _clear_air_outside(acc, radar: Radar, cut: Cut, proj, az0_deg: float, wind) -> None:
    """Clear-air echo of the gates no patch covered (acc[..., 0] == 0), carrying the sounding's
    ground-relative wind: ``wind`` = (heights, u, v) (m, m/s)."""
    import cupy as cp
    z0 = clear_air_z0(radar)
    if z0 <= 0 or wind is None:
        return
    nrad, ngate = acc.shape[:2]
    out = ~(acc[..., 0] > 0)
    if not bool(out.any()):
        return
    zw, ug, vg = (np.asarray(a, dtype=np.float64) for a in wind)
    R = cut.first + np.arange(ngate) * cut.gate
    conv = math.radians(float(proj.convergence(radar.lon)))
    azr = np.radians(az0_deg + (np.arange(nrad) + 0.5) * 360.0 / nrad) - conv
    sa = cp.asarray(np.sin(azr), dtype=cp.float32)[:, None]
    ca = cp.asarray(np.cos(azr), dtype=cp.float32)[:, None]
    x0, y0 = np.float32(radar.x), np.float32(radar.y)
    for off in SUB_OFFSETS:
        # the beam geometry is 1-D and stays float64; the per-gate echo is float32 (a cosmetic layer:
        # within 1e-4 dB of float64) and only where clear_air_z can be nonzero -- the gates whose beam is
        # 0 .. CLEAR_AIR_TOP + 600 m up, ~15 % of them; the rest added exactly 0 to acc
        el = math.radians(cut.elev + off * radar.beamwidth)
        h = np.sqrt(R * R + KE_RE * KE_RE + 2.0 * R * KE_RE * math.sin(el)) - KE_RE + radar.tower_m
        live = np.flatnonzero((h >= 0.0) & (h <= CLEAR_AIR_TOP + 600.0))
        if live.size == 0:
            continue
        g = slice(int(live[0]), int(live[-1]) + 1)
        h, Rg = h[g], R[g]
        s = KE_RE * np.arcsin(np.clip(Rg * math.cos(el) / (KE_RE + h), -1.0, 1.0))
        wgt = math.exp(-TWO_WAY * off * off)
        ce = np.cos(el + s / KE_RE)
        hc = cp.asarray(h, dtype=cp.float32)[None, :]
        sc = cp.asarray(s, dtype=cp.float32)[None, :]
        Za = clear_air_z(z0, CLEAR_AIR_TOP, hc, x0 + sc * sa, y0 + sc * ca, cp) * out[:, g]
        ue = cp.asarray(np.interp(h, zw, ug) * ce, dtype=cp.float32)[None, :]
        ve = cp.asarray(np.interp(h, zw, vg) * ce, dtype=cp.float32)[None, :]
        va = ue * sa + ve * ca
        wa = (wgt * Za).astype(cp.float32)
        acc[:, g, 8] += wa
        acc[:, g, 9] += wa * va



# --------------------------------------------------------------- contamination: the echo around a radar without storms
# What a WSR-88D shows around itself on the lowest tilts (the user's KLSX, KILX, KLVX and KDMX examples, 2026-12-27; the
# numbers below are measured off them): one noisy signal, seen where it crosses the radar's threshold.  Its mean (insects,
# Bragg scatter, what the clutter filter leaves of the ground) falls with range, farther out in some directions than
# others, in blotches some km across, with patches of stronger ground clutter 5-45 km out (a sharp near edge, a streaky
# tail down range); on it BLOOM_SD dB of scatter, partly along the beam (dashes one radial wide, shorter with range),
# partly gate by gate.  So strong places are dense and blue to green, weak ones a sprinkle of gates just over the
# threshold, and every place has some of each.  A Doppler cut's threshold is BLOOM_DOPPLER higher: velocity in the
# strong places only, a mix of in and out with the low-level wind's lean.
# How much there is, how far it reaches and where the patches are is drawn anew for every run and radar (_bloom) and
# changes slowly over AP_EVOLVE; the scatter is new every scan.  Storm echo wins on reflectivity; the other moments blend
# from the clutter's to the storm's over CONTAM_BLEND dB of reflectivity, so storm edges do not pop out.
# The radar's clear_air amount moves the signal 6 dB per doubling (0 = off).
CONTAM_BLEND = 10.0              # dB
CONTAM_MAX = 33.0                # dBZ
BLOOM_SD = 7.0                   # dB
BLOOM_DOPPLER = 14.0             # dB
# On top of it, what a real radar's clear air does: insects and Bragg scatter fill only the boundary
# layer (BIO_TOP: the echo fades as the beam climbs out of it, so higher tilts show a smaller ring), the
# bloom grows after sunset (stronger, denser and wider at night) and migrating birds then add their own airspeed
# (BIRD_SPEED, north in spring, south in fall), insects aligned with the wind give their highest ZDR
# where the beam crosses it broadside, and the towns within TOWN_CLUTTER_KM are fixed clusters of strong,
# still ground clutter on the low tilts.
BIO_TOP = 1600.0                 # m above ground
BIRD_SPEED = 9.0                 # m/s
TOWN_CLUTTER_KM = 60.0
CLUTTER_FILTERED = 20.0          # dBZ of storm echo: clutter is filtered out of it (no blend)
# Ground clutter follows the two-way beam pattern at the targets (-24 (theta / beamwidth)^2 dB, theta the beam centre's
# angle above them, floored by the sidelobes at GROUND_SIDELOBE): the patches and the towns weaken fast with tilt.
GROUND_TARGET_M = 15.0           # m: the height of what the beam sees on the ground
GROUND_SIDELOBE = -54.0          # dB, two-way
GROUND_MIN = 5.0                 # dBZ: weaker town clutter the filter takes out, or is lost in the noise
AP_EVOLVE = 1800.0               # s: the time the pattern takes to change into a new one


# One fused CUDA kernel each for _hash01 and _value_noise (the clutter layer calls them thousands of times a
# run, ~10 launches apiece otherwise; on the CPU backend ~10 passes over the arrays).  Same integer hash;
# the same float32 operations in the same order, each rounded on its own, so the noise is bit for bit the
# separate operations' (tests/test_radar_output).
_HASH_C = """
__device__ float oarht_hash01(long long ix, long long iy, long long seed) {
    long long h = (ix * 374761393LL + iy * 668265263LL + seed * 2246822519LL) & 0xFFFFFFFFLL;
    h = ((h ^ (h >> 13)) * 1274126177LL) & 0xFFFFFFFFLL;
    h = h ^ (h >> 16);
    return (float)(h & 0xFFFFFFLL) / 16777216.0f;
}
"""
_NOISE_KERNELS: dict = {}


def _noise_kernel(name: str):
    import cupy as cp
    k = _NOISE_KERNELS.get(name)
    if k is None:
        if name == "hash":
            k = cp.ElementwiseKernel("T ix, U iy, int64 seed", "float32 out",
                                     "out = oarht_hash01((long long)ix, (long long)iy, seed);",
                                     "oarht_hash01_k", preamble=_HASH_C)
        else:
            # __f*_rn: never contracted into a multiply-add, whatever the compile options (CuPy drops
            # ElementwiseKernel's once gpuwm's compiler hook is installed)
            k = cp.ElementwiseKernel("float32 x, float32 y, int64 seed", "float32 out", """
                float x0 = floorf(x), y0 = floorf(y);
                float fx = __fsub_rn(x, x0), fy = __fsub_rn(y, y0);
                float ux = __fmul_rn(__fmul_rn(fx, fx), __fsub_rn(3.0f, __fmul_rn(2.0f, fx)));
                float uy = __fmul_rn(__fmul_rn(fy, fy), __fsub_rn(3.0f, __fmul_rn(2.0f, fy)));
                long long ix = (long long)x0, iy = (long long)y0;
                float a = oarht_hash01(ix, iy, seed), b = oarht_hash01(ix + 1, iy, seed);
                float c = oarht_hash01(ix, iy + 1, seed), d = oarht_hash01(ix + 1, iy + 1, seed);
                float ab = __fadd_rn(a, __fmul_rn(__fsub_rn(b, a), ux));
                float cd = __fadd_rn(c, __fmul_rn(__fsub_rn(d, c), ux));
                out = __fadd_rn(ab, __fmul_rn(__fsub_rn(cd, ab), uy));""",
                "oarht_value_noise_rn_k", preamble=_HASH_C)
        _NOISE_KERNELS[name] = k
    return k


def _fused(xp, *arrays) -> bool:
    """The fused kernels serve CuPy arrays on either backend (the CPU one compiles them as C++ with
    -ffp-contract=off); NumPy arrays take the separate operations."""
    return xp is not np and all(getattr(a, "dtype", None) is not None for a in arrays)


def _hash01(ix, iy, seed: int, xp):
    """0..1 hash of integer lattice points (any shape) and a seed."""
    if _fused(xp, ix, iy):
        return _noise_kernel("hash")(ix, iy, int(seed))
    h = (ix.astype(xp.int64) * 374761393 + iy.astype(xp.int64) * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(xp.float32) / float(1 << 24)


def _value_noise(x, y, seed: int, xp):
    if _fused(xp, x, y) and x.dtype == y.dtype == np.float32:
        return _noise_kernel("noise")(x, y, int(seed))
    x0, y0 = xp.floor(x), xp.floor(y)
    fx, fy = x - x0, y - y0
    ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
    ix, iy = x0.astype(xp.int64), y0.astype(xp.int64)
    a, b = _hash01(ix, iy, seed, xp), _hash01(ix + 1, iy, seed, xp)
    c, d = _hash01(ix, iy + 1, seed, xp), _hash01(ix + 1, iy + 1, seed, xp)
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy


def _fbm(x, y, seed: int, octaves: int, xp):
    """RadarPainter's fbm: octaves at 2.03 x / 1.97 y the last, half the weight, seed + 101 each."""
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * _value_noise(x, y, seed + 101 * o, xp)
        norm += amp
        x, y, amp = x * 2.03, y * 1.97, amp * 0.5
    return tot / norm


def _site_seed(radar: Radar) -> int:
    """The seed of a radar's fixed ground pattern: its name and where it stands (a DOW or a portable radar moved
    elsewhere under the same name sees other ground)."""
    return zlib.crc32(f"{radar.icao} {radar.lat:.4f} {radar.lon:.4f}".encode()) & 0x7FFFFFFF


_TOWN_CLUTTER: dict = {}          # (radar, tilt geometry) -> the towns' fixed clutter (add_contamination)


def _bloom(radar: Radar, run: int) -> dict:
    """This run's echo around this radar (add_contamination): how far it is over the threshold at the radar (dB), its reach
    (km), the threshold there (dBZ), and its clutter patches (azimuth rad, near edge km, half width km, length km, dBZ)."""
    rng = np.random.default_rng([_site_seed(radar), int(run) & 0x7FFFFFFF])
    lively = float(rng.beta(1.3, 1.3))                                        # a quiet radar .. a busy one
    near = 0.4 if radar.kind == "dow" else 1.0                               # a truck's small antenna sees it close by only
    patches = []
    for _ in range(int(rng.integers(2, 6) + round(8 * lively))):
        r0 = float(4.0 + 38.0 * rng.beta(1.0, 2.2))
        patches.append((float(rng.uniform(0.0, 2.0 * math.pi)), near * r0, near * float(rng.uniform(1.6, 5.0) + 0.05 * r0),
                        near * float(rng.uniform(2.0, 11.0)), float(rng.uniform(6.0, 20.0) + 5.0 * lively)))
    return dict(seed=int(rng.integers(1, 2 ** 31)), over=float(-4.5 + 12.0 * lively), reach=near * float(rng.uniform(46.0, 66.0)),
                least=float(rng.uniform(-19.0, -11.0)), patches=patches)


def add_contamination(radar: Radar, cut: Cut, data: dict, t: float, drift=(0.0, 0.0), az0_deg: float = 0.0,
                      when=None, towns=None, run: int = 0) -> None:
    """The echo around the radar on one sampled cut (in place, after add_noise): ``t`` the scan's model time (s);
    ``drift`` the 0-1 km ground-relative wind (m/s) its insects line up with; ``when`` the scan's UTC datetime (the
    bloom grows after sunset, migrating birds fly at night in spring and fall); ``towns`` (n, 3) km east and north of
    the radar and population (fixed ground clutter); ``run`` the run's seed (its own pattern: _bloom)."""
    import cupy as cp
    amount = float(radar.clear_air)
    if amount <= 0:
        return
    b = _bloom(radar, run)
    ref, has = data["REF"], data["_has"]
    nrad, ng = ref.shape
    R = cut.first + np.arange(ng) * cut.gate
    el = math.radians(cut.elev)
    h = np.sqrt(R * R + KE_RE * KE_RE + 2.0 * R * KE_RE * math.sin(el)) - KE_RE + radar.tower_m
    s = KE_RE * np.arcsin(np.clip(R * math.cos(el) / (KE_RE + h), -1.0, 1.0)) / 1000.0       # ground km
    # insects and Bragg scatter fill the boundary layer: an echo 35 dB weaker by the time the beam is
    # BIO_TOP x 1.05 up (the ring shrinks with tilt, as a real one does), none above
    loss = 35.0 * np.clip((h - 0.45 * BIO_TOP) / (0.6 * BIO_TOP), 0.0, 1.0)
    # night: the bloom grows after sunset (insects, then migrating birds), strongest around 1 am local
    night, mig = 0.0, (0.0, 0.0)
    if when is not None:
        local = (when.hour + when.minute / 60.0 + radar.lon / 15.0) % 24.0
        night = 0.5 * (1.0 + math.cos(2.0 * math.pi * (local - 1.0) / 24.0))
        night = max(0.0, min(1.0, 1.6 * night - 0.6))
        if when.month in (3, 4, 5, 8, 9, 10, 11):                         # birds aloft: north in spring, south in fall
            head = math.radians(20.0 if when.month <= 5 else 200.0)
            mig = (BIRD_SPEED * night * math.sin(head), BIRD_SPEED * night * math.cos(head))
    # the beam pattern at the ground, along the radial
    theta = np.degrees(np.arctan2(h - GROUND_TARGET_M, np.maximum(R, 1.0)))
    pat = np.maximum(-24.0 * (theta / radar.beamwidth) ** 2, GROUND_SIDELOBE)
    reach_km = b["reach"] * (1.0 + 0.25 * night)
    keep = int(np.searchsorted(s, 1.9 * reach_km)) + 1
    if (loss >= 35.0).any():
        keep = min(keep, int(np.argmax(loss >= 35.0)) + 1)
    town_reach = (s < TOWN_CLUTTER_KM + 3.0) & (pat + 8.0 + 48.0 > GROUND_MIN)
    if towns is not None and len(towns) and town_reach.any():
        keep = max(keep, int(np.nonzero(town_reach)[0][-1]) + 1)
    keep = min(keep, ng)
    if keep <= 1:
        return
    sk = cp.asarray(s[:keep], dtype=cp.float32)[None, :]
    lk = cp.asarray(loss[:keep], dtype=cp.float32)[None, :]
    azr = np.radians(az0_deg + (np.arange(nrad) + 0.5) * 360.0 / nrad)
    az = cp.asarray(azr, dtype=cp.float32)[:, None]
    x, y = sk * cp.sin(az), sk * cp.cos(az)                                     # km east, north of the radar
    base = _site_seed(radar)
    scan = (base ^ int(t * 1000.0)) & 0x7FFFFFFF
    gi, gj = cp.arange(nrad)[:, None], cp.arange(keep)[None, :]
    hs = lambda k: _hash01(gi + 0 * gj, gj + 0 * gi, scan + k, cp)              # fresh every scan
    hg = lambda k: _hash01(cp.floor(x / 0.25), cp.floor(y / 0.25), base + k, cp)  # fixed on the ground
    r = sk
    # the pattern, changing slowly: how far and how dense each direction is, and blotches some km across
    ph = t / AP_EVOLVE
    k0, f = int(math.floor(ph)), ph - math.floor(ph)
    f = f * f * (3.0 - 2.0 * f)

    def slow(u, v, k, octaves=2):
        return ((1.0 - f) * _fbm(u, v, (b["seed"] + 7919 * k0 + k) & 0x7FFFFFFF, octaves, cp)
                + f * _fbm(u, v, (b["seed"] + 7919 * (k0 + 1) + k) & 0x7FFFFFFF, octaves, cp))
    sector = cp.clip(2.3 * slow(2.2 * cp.sin(az) + 40.0, 2.2 * cp.cos(az) + 40.0, 11, 4) - 0.65, 0.0, 1.0)
    blotch = cp.clip(2.0 * slow(x / 9.0 + 60.0, y / 9.0 + 60.0, 23, 3) - 0.5, 0.0, 1.0)
    warm = slow(x / 4.0 + 20.0, y / 4.0 + 80.0, 37, 3) - 0.5
    # the threshold: what the weakest gates shown read
    least = np.interp(s[:keep], [0.0, 25.0, 70.0, 120.0], [b["least"], -10.5, -7.0, -3.0]) + (radar.sens_50km + 5.0) * 0.6
    if cut.kind == "dop":
        least = least + BLOOM_DOPPLER
    least = cp.asarray(least, dtype=cp.float32)[None, :]
    # the mean signal over it, dB
    far = r / (reach_km * (0.7 + 0.6 * sector))
    rays = slow(20.0 * cp.sin(az) + 90.0, 20.0 * cp.cos(az) + 90.0, 53) - 0.5       # what stands near the radar: weaker and stronger spokes
    over = (b["over"] + 6.0 * math.log2(amount) + 3.0 * night - 12.0 * far ** 1.8 + 16.0 * (blotch - 0.5) + 6.0 * (sector - 0.5)
            + 38.0 * warm + 20.0 * rays * cp.clip(r / 8.0, 0.2, 1.0) - 0.9 * lk)
    over = cp.maximum(over, -17.0 - 3.0 * far - lk)                           # a few gates, far out
    if cut.kind == "dop":
        over = over - BLOOM_DOPPLER
    # the patches: sharp on the near side, a tail down range, the ground in them uneven
    wa, wr = _fbm(x / 2.5 + 9.0, y / 2.5 + 9.0, b["seed"] % 100003, 2, cp) - 0.5, _fbm(x / 3.0 + 70.0, y / 3.0, b["seed"] % 100019, 2, cp) - 0.5
    rough = _fbm(x / 1.4, y / 1.4, b["seed"] % 100043, 2, cp) - 0.5
    beam = cp.asarray(np.minimum(pat[:keep] + 8.0, 0.0), dtype=cp.float32)[None, :]
    pdb = cp.full_like(over, -99.0)
    for n, (a0, r0, wide, length, peak) in enumerate(b["patches"]):
        side = ((az - a0 + math.pi) % (2.0 * math.pi) - math.pi) * r + 12.0 * wa
        down = r - r0 * (1.0 + 0.22 * night) + 16.0 * wr
        fall = (side / wide) ** 2 + cp.where(down < 0.0, (down / 1.8) ** 2, (down / length) ** 1.4)
        # they come and go a little, each in its own time
        strong = peak + 6.0 * (float(_value_noise(np.array([ph * 1.5 + 13.0 * n]), np.array([0.0]), b["seed"] % 99991, np)[0]) - 0.5)
        pdb = cp.maximum(pdb, strong - 8.0 * fall)
    patch = pdb + beam + 26.0 * rough - least > over
    over = cp.where(patch, pdb + beam + 26.0 * rough - least, over)
    # the scatter: along each radial on its own (a little of it shared with the next, more so far out), and gate by gate
    along = cp.asarray(np.cumsum(cut.gate / 1000.0 / (0.6 + 1.2 / (1.0 + (s[:keep] / 26.0) ** 2))), dtype=cp.float32)[None, :] + 0 * az
    lane = gi.astype(cp.float32) + 0 * sk
    share = cp.clip(r / 45.0, 0.12, 0.85)
    dash = ((1.0 - share) * (_value_noise(along, lane, scan, cp) - 0.5) + share * (_value_noise(along, lane / 2.0, scan + 7, cp) - 0.5)) / (0.24 * cp.sqrt((1.0 - share) ** 2 + share ** 2))
    p = cp.clip(hs(99), 1e-4, 1.0 - 1e-4)
    grain = cp.log(p / (1.0 - p)) / 1.81                                     # logistic: a few gates well over the rest
    cref = least + over + BLOOM_SD * (1.0 * dash + 0.27 * grain)
    hit = (cref > least) & (hs(5) > 0.07)                                     # (the clutter filter takes a gate here and there)
    cref = cp.minimum(cref, CONTAM_MAX - 6.0 * hs(41))
    air = data.get("_air_vel")
    air = cp.nan_to_num(air[:, :keep], nan=0.0) if air is not None else cp.zeros_like(cref)
    bird = (mig[0] * cp.sin(az) + mig[1] * cp.cos(az)) * math.cos(el)          # birds' own airspeed, radial
    # the clutter in a gate pulls its velocity toward zero and the few pulses scatter it, dash by dash
    lean = _value_noise(along, lane, scan + 61, cp) - 0.5
    cvel = 0.28 * (air + bird) + 23.0 * lean + 5.0 * (hs(9) - 0.5)
    gale = cp.clip((cp.abs(air) - 18.0) / 12.0, 0.0, 1.0)         # a tornado's or a gust front's wind shows through
    cvel = cvel + gale * (air + 2.5 * (hs(9) - 0.5) - cvel)
    csw = 1.5 + 4.0 * hs(15)
    # insects line up with the wind: highest ZDR where the beam crosses it broadside
    wdir = math.atan2(drift[0], drift[1])
    cross = cp.sin(az - wdir) ** 2
    # (1-3 dB typical, ~4.5 at most broadside: 5-7 dB everywhere read as noise next to a storm's 0-3 dB rain)
    czdr = 0.6 + 3.2 * cross * (0.6 + 0.4 * blotch) + (hs(11) - 0.5) * 1.5
    czdr = cp.where(patch, -3.0 + 8.0 * hs(29), czdr)
    ccc = 0.35 + 0.5 * hs(13)
    hit = hit & (cref > -30.0)
    if towns is not None and len(towns):
        # the towns' clutter stands still: worked out once per radar and tilt geometry, not every scan
        tkey = (radar.icao, round(radar.lat, 4), round(radar.lon, 4), round(float(cut.elev), 3), nrad, keep, float(cut.first), float(cut.gate),
                round(float(az0_deg), 3), len(towns), b["seed"])
        town = _TOWN_CLUTTER.get(tkey)
        if town is None:
            t_db = cp.full(x.shape, -99.0, dtype=cp.float32)
            t_hit = cp.zeros(x.shape, dtype=bool)
            h51, h53 = hg(51), hg(53)
            near = towns[np.hypot(towns[:, 0], towns[:, 1]) < TOWN_CLUTTER_KM]
            near = near[np.argsort(-near[:, 2])][:40]
            for tx, ty, pop in near[np.random.default_rng(b["seed"]).random(len(near)) < 0.25]:        # the filter takes most of them
                tr = float(np.clip(0.35 + 0.45 * math.log10(max(pop, 300.0) / 1000.0), 0.3, 2.5))     # km
                d = cp.hypot(x - float(tx), y - float(ty))
                in_town = (d < tr) & (h51 < 0.55 * (1.0 - d / tr) + 0.15)
                tdb = 18.0 + 22.0 * h53 * (1.0 - 0.5 * d / tr) + 4.0 * math.log10(max(pop, 300.0) / 3000.0)
                t_db = cp.where(in_town, cp.maximum(t_db, tdb), t_db)
                t_hit = t_hit | in_town
            if len(_TOWN_CLUTTER) > 64:
                _TOWN_CLUTTER.clear()
            town = _TOWN_CLUTTER[tkey] = (t_db, t_hit)
        # buildings stand above the shadowing: the beam pattern alone weakens them (8 dB: theirs near the radar)
        # (and flicker a little: trees and traffic among them, the clutter filter now and then taking a gate)
        t_db = town[0] + cp.asarray(pat[:keep] + 8.0, dtype=cp.float32)[None, :] + 5.0 * (hs(55) - 0.5)
        t_hit = town[1] & (hs(57) > 0.15)
        take = t_hit & (t_db > GROUND_MIN) & ~(hit & (cref >= t_db))
        cref = cp.where(take, t_db, cref)
        cvel = cp.where(take, (hs(25) - 0.5) * 1.6, cvel)
        csw = cp.where(take, 0.5 + 1.5 * hs(27), csw)
        czdr = cp.where(take, -3.0 + 8.0 * hs(29), czdr)
        ccc = cp.where(take, 0.4 + 0.45 * hs(31), ccc)
        hit = hit | take
    # storm echo wins on reflectivity; the rest blend by how far it is above the clutter -- at weak echo
    # edges only: in precipitation (CLUTTER_FILTERED dBZ and up) the clutter filter takes the clutter out,
    # so a storm over a town keeps its own reflectivity and CC (it used to read as a debris signature)
    sref = cp.where(has[:, :keep], ref[:, :keep], -32.0)
    w = cp.clip((sref - cref) / CONTAM_BLEND + 0.5, 0.0, 1.0)
    w = cp.where(has[:, :keep], w * w * (3.0 - 2.0 * w), 0.0)
    w = cp.where(sref >= CLUTTER_FILTERED, 1.0, w)
    for name, cv in (("VEL", cvel), ("SW", csw), ("ZDR", czdr), ("RHO", ccc)):
        a = data[name]
        a[:, :keep] = cp.where(hit, w * a[:, :keep] + (1.0 - w) * cv, a[:, :keep])
    won = hit & (~has[:, :keep] | ((cref > sref) & (sref < CLUTTER_FILTERED)))
    ref[:, :keep] = cp.where(won, cref, ref[:, :keep])
    has[:, :keep] |= hit
    data["_has"] = has
    contam = cp.zeros(has.shape, dtype=bool)
    contam[:, :keep] = hit
    data["_clutter"] = cp.zeros(has.shape, dtype=bool)      # the gates that are not a storm's (no debris signature there)
    data["_clutter"][:, :keep] = won
    data["_contam"] = contam                     # shown below the echo floor

# Ground clutter from the terrain: where the beam meets the hills it returns from their faces, a fixed
# pattern on the ground with no motion (CC low, ZDR wild), much stronger than the flat ground's.  The
# clutter filter leaves only a residue (TERRAIN_CLUTTER dBZ for a whole beam at 20 km, weaker with range as a
# surface target in a growing beam) and takes it out of precipitation (CLUTTER_FILTERED), as for the towns.
TERRAIN_CLUTTER = 48.0
TERRAIN_FACE_M = 2500.0          # m down range from where the beam meets a slope that still returns clutter


def add_terrain_clutter(radar: Radar, cut: Cut, data: dict, t: float) -> None:
    """The hills' clutter on one sampled cut (sample_cut's "_terrain"; in place, after add_contamination)."""
    import cupy as cp
    f = data.get("_terrain")
    if f is None or float(radar.clear_air) <= 0:
        return
    ref, has = data["REF"], data["_has"]
    nrad, ng = ref.shape
    from cupyx.scipy import ndimage as cnd
    f = f[:, :ng]
    if not bool((f > 0.02).any()):
        return
    # the slope facing the radar returns all the way up from where the beam first meets it (TERRAIN_FACE_M down
    # range, weakening), and the beam is a radial or so wide
    n = max(2, int(round(TERRAIN_FACE_M / cut.gate)))
    k = cp.asarray(np.exp(-np.arange(n) / (0.5 * n)), cp.float32)
    face = f.copy()
    for d in range(1, n):
        face[:, d:] = cp.maximum(face[:, d:], f[:, :-d] * k[d])
    face = cnd.maximum_filter1d(face, 3, axis=0, mode="wrap")
    R = cp.asarray(cut.first + np.arange(ng) * cut.gate, cp.float32)[None, :]
    azr = cp.asarray(np.radians((np.arange(nrad) + 0.5) * 360.0 / nrad), cp.float32)[:, None]
    x, y = R * cp.sin(azr) / 1000.0, R * cp.cos(azr) / 1000.0
    base = _site_seed(radar)
    scan = (base ^ int(t * 1000.0)) & 0x7FFFFFFF
    gi, gj = cp.arange(nrad)[:, None], cp.arange(ng)[None, :]
    hs = lambda k: _hash01(gi + 0 * gj, gj + 0 * gi, scan + k, cp)               # fresh every scan
    hg = lambda k: _value_noise(x / 0.6, y / 0.6, base + k, cp)                   # fixed on the ground, blotchy
    patch = hg(59)
    # bare rock faces hold steady; the woods on the slopes speckle and come and go scan to scan
    steady = _hash01(cp.floor(x / 0.25), cp.floor(y / 0.25), base + 75, cp) < 0.5
    e = -cp.log(cp.maximum(hs(77), 1e-6)) - cp.log(cp.maximum(hs(79), 1e-6))
    hit = ((face > 0.02) & (patch > 0.38 + 0.4 * (1.0 - cp.minimum(face / 0.3, 1.0)))     # grazing: sparse
           & (steady | (hs(73) > 0.2)))
    cref = (TERRAIN_CLUTTER + 10.0 * cp.log10(cp.maximum(face, 1e-3)) - 10.0 * cp.log10(cp.maximum(R, 2.0e4) / 2.0e4)
            + 18.0 * (patch - 0.65) + 8.0 * (_hash01(cp.floor(x / 0.25), cp.floor(y / 0.25), base + 61, cp) - 0.5)
            + cp.where(steady, 3.0 * (hs(63) - 0.5), 10.0 * cp.log10(e / 2.0) + 1.2))
    hit = hit & (cref > radar.floor_dbz)
    sref = cp.where(has, ref, -99.0)
    take = hit & (sref < CLUTTER_FILTERED) & (cref > sref)
    ref[...] = cp.where(take, cref, ref)
    for name, val in (("VEL", (hs(65) - 0.5) * 1.2), ("SW", 0.4 + 1.2 * hs(67)), ("ZDR", -4.0 + 9.0 * hs(69)),
                      ("RHO", 0.35 + 0.45 * hs(71))):
        a = data.get(name)
        if a is not None:
            a[...] = cp.where(take, val, a)
    has |= take
    data["_has"] = has
    if "_contam" in data:
        data["_contam"] = data["_contam"] | take
        data["_clutter"] = data["_clutter"] | take


# --------------------------------------------------------------- sampling
def _beam_width(acc, daz_deg: float, bw: float = BEAMWIDTH):
    """The beam's width across azimuth: each gate's sums blended with the neighbouring
    radials' by the two-way pattern of the effective beam (TWO_WAY), which a gate on the
    beam's centre line alone misses.  The next 0.5-degree radial weighs 0.26 (the beam is
    1.02 degrees wide), the next 1-degree one 0.06.  At range this joins a hook's model-scale
    fragments into the band a real radar shows, while a tornado's couplet stays gate-to-gate.
    Returns the blended sums and their total weight."""
    import cupy as cp
    width = (EFFECTIVE_BEAMWIDTH[daz_deg < 0.75] if abs(bw - BEAMWIDTH) < 1e-6
             else math.sqrt(bw * bw + (0.9 * daz_deg) ** 2))
    out, total = acc.copy(), 1.0
    for k in (1, 2):
        w = math.exp(-TWO_WAY * (k * daz_deg / width) ** 2)
        if w < 0.02:
            break
        out += w * (cp.roll(acc, k, axis=0) + cp.roll(acc, -k, axis=0))
        total += 2.0 * w
    return out, total


def sample_cut(radar: Radar, cut: Cut, proj: geo.Lambert, fields: list[PatchRadarFields],
               az0_deg: float = 0.0, moments: tuple | None = None, wind=None, terrain=None) -> dict:
    """Sample one cut from every patch; returns float arrays per moment.  ``wind`` (heights,
    u, v: the sounding's ground-relative wind) gives clear air outside the patches its motion.
    ``terrain`` (terrain.Terrain): the beam starts at the radar's own ground, the hills block it.
    A DOW sees no debris (the user's choice); the tornadoes' winds (the couplets) it does see."""
    import cupy as cp

    nrad = cut.nrad
    daz = 360.0 / nrad
    # sampled to n_far: the echoes beyond a Doppler cut's own range fold into it (range_fold)
    ngate = max(cut.n_ref, cut.n_far if cut.kind in ("dop", "both") else 0)
    acc = cp.zeros((nrad, ngate, NCH), dtype=cp.float32)
    args = np.zeros((), dtype=_sweep_struct_dtype())
    args["lat0"] = math.radians(radar.lat)
    args["lon0"] = math.radians(radar.lon)
    args["h0"] = radar.tower_m
    args["elev"] = math.radians(cut.elev)
    args["az0"] = math.radians(az0_deg + 0.5 * daz)
    args["daz"] = math.radians(daz)
    args["r0"] = cut.first
    args["dr"] = cut.gate
    args["bw"] = math.radians(radar.beamwidth)
    args["hole"] = 1 if radar.kind == "dow" else 0        # vortex holes: the DOW's beam only (the user's choice)
    args["nrad"] = nrad
    args["ngate"] = ngate
    args["pn"] = proj.n
    args["pF"] = proj.F
    args["prho0"] = proj.rho0
    args["plon0"] = math.radians(proj.lon0)
    args["pR"] = geo.R_EARTH
    args["ca_z0"] = clear_air_z0(radar)
    args["ca_top"] = CLEAR_AIR_TOP
    sl_off, sl_h, sl_v, sl_x = antenna_sidelobes(radar.kind)
    args["nsl"] = len(sl_off)
    for name, val in (("sloff", sl_off), ("slh", sl_h), ("slv", sl_v), ("slx", sl_x)):
        args[name][:len(val)] = val
    blk = None
    if terrain is not None:
        g, args["gx0"], args["gy0"], args["gdx"], args["gn"], ground = ground_raster(radar, terrain)
        args["h0"] = ground + radar.tower_m
        blk = cp.zeros((nrad, ngate), dtype=cp.uint8)
        _launch("beam_block", nrad, (args, g, blk), tpb=64)
    for f in fields:
        args["x0"], args["y0"], args["dx"] = f.x0, f.y0, f.dx
        args["nx"], args["ny"], args["nz"] = f.nx, f.ny, f.nz
        args["ztop"] = f.ztop
        vort, tab = getattr(f, "tornadoes", None), getattr(f, "tornado_winds", None)
        args["nvort"] = 0 if vort is None else len(vort)
        args["nvk"], args["nvr"] = tab.shape[1:] if args["nvort"] else (0, 0)
        deb = [] if radar.kind == "dow" else getattr(f, "debris", None) or []
        args["ndeb"] = len(deb)
        if deb:
            ends = np.cumsum([0] + [d.a.size for d in deb])
            deb_args = (cp.asarray([(d.x0, d.y0, d.dx) for d in deb], cp.float32),
                        cp.asarray([(d.nx, d.ny, len(d.a), at) for d, at in zip(deb, ends.tolist())], cp.int64),
                        cp.concatenate([d.a.ravel() for d in deb]))
        else:
            deb_args = (np.intp(0),) * 3
        if f.lzh is None:                        # fields built without finish(): their logs now
            f.lzh, f.lzv, f.lrz = (cp.log(cp.maximum(a, Z_FLOOR)) for a in (f.zh, f.zv, f.rz))
        _launch("sample_sweep", nrad * ngate,
                (args, f.z_h, f.lzh, f.lzv, f.lrz, f.kdp, f.vt, f.uc, f.vc, f.wc,
                 f.tke if f.tke is not None else np.intp(0), f.ahi, f.dh,
                 cp.asarray(vort) if args["nvort"] else np.intp(0),
                 tab if args["nvort"] else np.intp(0), *deb_args,
                 f.hgt if (blk is not None and f.hgt is not None) else np.intp(0),
                 blk if blk is not None else np.intp(0), acc))
    _clear_air_outside(acc, radar, cut, proj, az0_deg, wind)
    # beam weights of the 5 sub-beams that are above ground (all, normally): one radial's sums, before the beam across
    # azimuth adds its neighbours'
    wsub = float(sum(math.exp(-TWO_WAY * o * o) for o in SUB_OFFSETS))
    kscale = LAMBDA_S / cut.wavelength                      # the fields' S-band KDP at this radar's wavelength
    pia_h, pia_dp = path_attenuation(acc[..., 6] * (kscale / wsub), acc[..., 10] / wsub, cut.wavelength, cut.gate)
    raw = acc
    acc, across = _beam_width(raw, daz, radar.beamwidth)
    wsum = wsub * across
    kdp = acc[..., 6] * (kscale / wsum)
    # the hail spikes, from the echo as it is (the spike's own path loses what it crosses)
    Zi = acc[..., 1]
    Zisafe = cp.maximum(Zi, 1e-12)
    vel_i = acc[..., 4] / Zisafe
    sw_i = cp.sqrt(cp.maximum(acc[..., 5] / Zisafe - vel_i * vel_i, 0.0) + 0.6667 * acc[..., 7] / Zisafe + 0.8 ** 2)
    spike = three_body_spikes(cut, radar, Zi / wsum, vel_i, sw_i, acc[..., 11] / Zisafe, acc[..., 10] / wsum, kdp,
                              pia_h, pia_dp)
    del Zisafe, vel_i, sw_i
    # what the radial loses on the way out and back, H and V (the main beam's and its vertical sidelobes' echo)
    aH = 10.0 ** (-0.1 * pia_h)
    aV = 10.0 ** (-0.1 * (pia_h + pia_dp))
    aX = cp.sqrt(aH * aV)
    for c, att in ((1, aH), (2, aV), (3, aX), (4, aH), (5, aH), (7, aH), (12, aH), (13, aV), (14, aX), (15, aH),
                   (16, aH)):
        acc[..., c] *= att
    add_azimuth_sidelobes(acc, raw, aH, aV, aX, radar, cut)
    del raw, aH, aV, aX
    for c, s_ in ((1, 12), (2, 13), (3, 14), (4, 15), (5, 16)):
        acc[..., c] += acc[..., s_]
    if spike is not None:
        for c, key in ((1, "zh"), (2, "zv"), (3, "rz"), (4, "vz"), (5, "v2z")):
            acc[..., c] += wsum * spike[key]
    Zs = acc[..., 1]
    has = Zs > 1.0e-6
    Z = Zs / wsum
    dbz = cp.where(has, 10.0 * cp.log10(cp.maximum(Z, 1e-10)), -99.0)
    out = {"REF": dbz}
    Zsafe = cp.maximum(Zs, 1e-12)
    vel = acc[..., 4] / Zsafe
    var = cp.maximum(acc[..., 5] / Zsafe - vel * vel, 0.0)
    tke = acc[..., 7] / Zsafe
    sw = cp.sqrt(var + 0.6667 * tke + 0.8 ** 2)   # radial variance of isotropic SGS turbulence
    out["VEL"] = vel
    out["SW"] = sw
    zdr = 10.0 * cp.log10(cp.maximum(Zs, 1e-12) / cp.maximum(acc[..., 2], 1e-12))
    out["ZDR"] = cp.clip(zdr, -7.9, 7.9)
    # the beam's mixture: rho_hv = sum(rho sqrt(Zh Zv)) / sqrt(sum Zh * sum Zv), lower where the
    # beam spans different ZDR (hail core edges, the ZDR arc) as a real beam's is
    rho = cp.clip(acc[..., 3] / cp.sqrt(Zsafe * cp.maximum(acc[..., 2], 1e-12)), 0.2, 1.05)
    out["RHO"] = rho
    phi = 60.0 + 2.0 * cp.cumsum(kdp, axis=1) * (cut.gate / 1000.0)
    out["PHI"] = cp.mod(phi, 360.0)
    out["_has"] = has
    out["_ngate"] = cut.n_ref
    aw = acc[..., 8]
    out["_air_vel"] = cp.where(aw > 1.0e-6, acc[..., 9] / cp.maximum(aw, 1.0e-6), cp.nan)
    if blk is not None:
        # the share of the beam's power meeting the ground at each gate: the sub-beams blocked there and not
        # before (add_terrain_clutter)
        wsb = np.array([math.exp(-TWO_WAY * o * o) for o in SUB_OFFSETS])
        lut = cp.asarray([sum(wsb[k] for k in range(5) if b >> k & 1) / wsb.sum() for b in range(32)], cp.float32)
        prev = cp.concatenate([cp.zeros((nrad, 1), cp.uint8), blk[:, :-1]], axis=1)
        out["_terrain"] = lut[(blk & ~prev).astype(cp.int32)]
    return out


# Measurement noise.  A radar's moments are estimates from a few dozen pulses per gate, so they
# scatter about the true value, the more so as the signal-to-noise ratio falls (with range and toward
# an echo's edge): the grain of real reflectivity, speckled CC in rain, low CC and random velocities
# at weak echo edges (Doviak & Zrnic 1993; Melnikov & Zrnic 2007).  Standard deviations at high SNR
# for a super-resolution sweep at VCP timing (reflectivity ~1 dB), for faster volumes scaled by the
# 4th root of the fewer pulses: a radar that fast is a phased array, whose beam multiplexing wins
# back part of them (the square root gave 2-3 dB of speckle at 1-2.5 min volumes, which broke up
# hook echoes' outlines).  Velocity: ~1 m/s at a 3-4 m/s spectrum width on a super-resolution radial
# (25 pulses at ~1 kHz; Doviak & Zrnic 1993, 6.22).  It was 1.2 x sqrt(SW / 2), 1.5-2 m/s in storms: a
# speckle that broke inbound and outbound regions into patches, though the sampled winds are smooth.
SENS_50KM = -5.0                  # dBZ at 50 km with SNR 0 dB in each polarization channel
SNR_THRESHOLD = 2.0               # dB: weaker gates are below threshold (no data), as the RDA censors them
NOISE_HIGH_SNR = {"REF": 2.0, "VEL": 0.8, "SW": 1.0, "ZDR": 0.8, "PHI": 3.0}   # ZDR: real 0.5 deg speckles ~1 dB gate to gate


def add_noise(radar: Radar, cut: Cut, data: dict, seed: int) -> None:
    """Scatter one sampled cut's moments (``sample_cut``'s arrays, in place) like real estimates."""
    import cupy as cp

    rs = cp.random.RandomState(seed)
    Z, has = data["REF"], data["_has"]
    shape = Z.shape
    r_km = (cut.first + cp.arange(shape[1], dtype=cp.float32) * cut.gate) / 1000.0
    snr_db = Z - (radar.sens_50km + 20.0 * cp.log10(r_km / 50.0))[None, :]
    has = has & (snr_db >= SNR_THRESHOLD)
    data["_has"] = has
    inv = 10.0 ** (-cp.clip(snr_db, SNR_THRESHOLD, 60.0) / 10.0)        # 1 / SNR
    k = min(max(radar.dwell_factor, 0.5), 9.0) ** 0.25 * (1.0 if cut.super_res else 1.0 / math.sqrt(2.0))
    g = lambda: rs.standard_normal(shape, dtype=cp.float32)
    s = NOISE_HIGH_SNR
    data["REF"] = cp.where(has, Z + s["REF"] * k * cp.sqrt(1.0 + 2.0 * inv) * g(), Z)
    sw = data["SW"]
    spread = cp.sqrt(1.0 + 4.0 * inv)
    vel = data["VEL"] + s["VEL"] * k * cp.sqrt(cp.maximum(sw, 1.0) / 2.0) * spread * g()
    # at low SNR the velocity estimate is noise: any value across the Nyquist interval
    junk = rs.random_sample(shape, dtype=cp.float32) < 1.0 / (1.0 + (1.0 / (inv * 1.5)) ** 2)
    vn = cut.nyquist
    data["VEL"] = cp.where(junk, (rs.random_sample(shape, dtype=cp.float32) * 2.0 - 1.0) * vn, vel)
    data["SW"] = cp.maximum(sw + s["SW"] * k * spread * g() + cp.minimum(2.0 * inv, 4.0), 0.0)
    data["ZDR"] = cp.clip(data["ZDR"] + s["ZDR"] * k * spread * g(), -7.9, 7.9)
    # CC: noise power the processor does not fully remove pulls it down at low SNR, and its
    # scatter grows as it falls (sd ~ (1 - rho^2))
    rho = data["RHO"] * cp.sqrt(1.0 / (1.0 + inv))
    # pure rain reads a steady 0.98-1.0: little scatter at high SNR, never past 1
    data["RHO"] = cp.clip(rho + (0.25 * (1.0 - rho * rho) + 0.002) * k * (1.0 + 2.0 * inv) * g(), 0.2, 1.0)
    data["PHI"] = cp.mod(data["PHI"] + s["PHI"] * k * spread * g(), 360.0)
    # clear-air noise: a sprinkle of empty gates where noise alone crossed the threshold -- just over
    # it, with random velocities, wide spectrum width, low CC and any ZDR
    if radar.clear_air > 0:
        u = lambda: rs.random_sample(shape, dtype=cp.float32)
        spk = (~has) & (u() < CLEAR_AIR_SPECKLE * min(float(radar.clear_air), 2.0)) & (r_km < 230.0)[None, :]
        sens = (radar.sens_50km + 20.0 * cp.log10(r_km / 50.0))[None, :]
        data["REF"] = cp.where(spk, sens + SNR_THRESHOLD + 4.0 * u(), data["REF"])
        data["VEL"] = cp.where(spk, (2.0 * u() - 1.0) * cut.nyquist, data["VEL"])
        data["SW"] = cp.where(spk, 4.0 + 4.0 * u(), data["SW"])
        data["ZDR"] = cp.where(spk, cp.clip(0.3 + 1.5 * rs.standard_normal(shape, dtype=cp.float32), -4.0, 4.0), data["ZDR"])
        data["RHO"] = cp.where(spk, 0.2 + 0.4 * u(), data["RHO"])
        data["_has"] = has | spk


# Attenuation.  Every radar's beam loses power through rain and hail, more the shorter its wavelength: a WSR-88D
# (10.7 cm) a dB or two behind the heaviest cores, a C-band radar (TDWR, 5.3 cm) 10-20 dB behind a hail core, a DOW
# (X band, 3.2 cm) its signal behind a core altogether -- the "attenuation shadow", a weak or empty wedge downrange,
# with ZDR biased low there.  Specific attenuation (one way) at each gate: rain's alpha x KDP and differential
# beta x KDP (KDP at the radar's wavelength; Bringi & Chandrasekar 2001, Ryzhkov & Zrnic 2019), and hail's as
# PIA_HAIL dB/km per unit of the fields' hail index ((Z_hail / 10^6)^0.6, wetter hail more: radar_fields), which Mie
# scattering makes far stronger than rain's at C and X band (Ryzhkov et al. 2013; Gu et al. 2011).  Summed two-way
# along each radial in front of each gate (half the gate's own), at most ATTEN_MAX (beyond it the echo is gone).  The
# lost signal is lost from the signal-to-noise ratio too (add_noise censors it, its CC falls and its ZDR scatters).
# (wavelength m, alpha dB per deg of KDP, beta, hail dB/km per unit index)
ATTENUATION = ((0.1071, 0.017, 0.004, 0.03), (0.0532, 0.073, 0.016, 0.6), (0.0318, 0.28, 0.045, 1.2))
HAIL_ADP = 0.1                    # differential attenuation by hail, of its attenuation (melting hail's torus)
ATTEN_MAX = 60.0                  # dB, two-way
ATTEN_DP_MAX = 12.0               # dB of differential attenuation


def attenuation_coefficients(wavelength: float) -> tuple:
    """(alpha, beta, hail) at a wavelength (m): ATTENUATION's, interpolated in log wavelength."""
    lw = [math.log(r[0]) for r in ATTENUATION]
    x = min(max(math.log(wavelength), lw[-1]), lw[0])
    for (a, b) in ((0, 1), (1, 2)):
        if lw[b] <= x <= lw[a]:
            t = (lw[a] - x) / (lw[a] - lw[b])
            return tuple(math.exp((1 - t) * math.log(ATTENUATION[a][c]) + t * math.log(ATTENUATION[b][c]))
                         for c in (1, 2, 3))
    return ATTENUATION[0][1:]


def path_attenuation(kdp, ahi, wavelength: float, gate_m: float):
    """Two-way path-integrated attenuation (dB) to each gate of each radial, H and differential (H - V), from the
    radials' KDP (deg/km at this wavelength) and hail index."""
    import cupy as cp
    alpha, beta, hail = attenuation_coefficients(wavelength)
    k = cp.maximum(kdp, 0.0)
    a = alpha * k + hail * ahi
    d = beta * k + HAIL_ADP * hail * ahi
    km = gate_m / 1000.0
    pia = 2.0 * (cp.cumsum(a, axis=1) - 0.5 * a) * km
    pdp = 2.0 * (cp.cumsum(d, axis=1) - 0.5 * d) * km
    return cp.minimum(pia, ATTEN_MAX).astype(cp.float32), cp.minimum(pdp, ATTEN_DP_MAX).astype(cp.float32)


# The antenna's sidelobes.  A dish's pattern is not just its main lobe: rings of sidelobes surround it, ~25-30 dB
# down one way (50-60 two way), then weaker far out.  A core of 65-75 dBZ next to the beam -- beside it in azimuth,
# above or below it in elevation -- sends back enough through them to show as weak echo (10-25 dBZ) where there is
# none: the faint halo round intense cores, echo over a storm's top at the tilts above its core.  It carries the
# core's velocity, and its ZDR and CC are those of the H and V patterns' sidelobes, which differ (an E-plane and an
# H-plane illumination): CC low, ZDR biased.  Each radar's pattern is that of its dish (ANTENNA: a circular
# aperture's illumination tapered as p + (1 - p)(1 - r^2)^n, its V plane tapered a little more, a floor where the
# reflector's surface errors and the feed's spillover take over), scaled to the radar's beamwidth: a WSR-88D's first
# sidelobe ~-31 dB, a TDWR's ~-27, an international C band's ~-26, a DOW's ~-22 (a small dish on a truck).  Across
# azimuth the sidelobes beyond the main lobe's first null are convolved round each sweep (add_azimuth_sidelobes);
# above and below, SL_MAX elevations are sampled per gate (sample_sweep), each the mean pattern over its band.
ANTENNA = {"wsr88d": (2.0, 0.22, 0.3, -50.0), "legacy": (2.0, 0.22, 0.3, -50.0), "tdwr": (1.6, 0.22, 0.3, -50.0),
           "cband": (1.5, 0.25, 0.3, -45.0), "dow": (1.0, 0.30, 0.3, -40.0)}
SIDELOBE_BANDS = (0.0, 0.6, 1.3, 2.2, 3.5, 5.5)    # beamwidths past the first null: the vertical samples' bands
_ANTENNA_CACHE: dict = {}
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def antenna_pattern(kind: str):
    """(theta (beamwidths, 0..20), one-way H amplitude, V amplitude, the H pattern's first null (beamwidths))."""
    got = _ANTENNA_CACHE.get(("pattern", kind))
    if got is not None:
        return got
    from scipy.special import j0
    n, p, dn, floor = ANTENNA.get(kind, ANTENNA["wsr88d"])
    t = np.linspace(0.0, 1.0, 801)
    u = np.linspace(0.0, 120.0, 12001)

    def amp(nn):
        e = p + (1.0 - p) * (1.0 - t * t) ** nn
        f = _trapezoid(e[None, :] * j0(u[:, None] * t[None, :]) * t[None, :], t, axis=1)
        return f / f[0]

    fh, fv = amp(n), amp(n + dn)
    i = int(np.argmax(fh * fh < 0.5))                               # the half-power point, one way
    p0, p1 = fh[i - 1] ** 2, fh[i] ** 2
    u3 = float(u[i - 1] + (p0 - 0.5) / (p0 - p1) * (u[i] - u[i - 1]))
    theta = u / (2.0 * u3)                                            # -3 dB one way at half a beamwidth
    keep = theta <= 20.0
    lo = 10.0 ** (floor / 20.0)
    fh = np.sign(fh[keep]) * np.maximum(np.abs(fh[keep]), lo)
    fv = np.sign(fv[keep]) * np.maximum(np.abs(fv[keep]), lo)
    theta = theta[keep]
    null = float(theta[np.argmax(fh < 0.0)])
    got = (theta, fh, fv, null)
    _ANTENNA_CACHE[("pattern", kind)] = got
    return got


def antenna_sidelobes(kind: str) -> tuple:
    """The vertical sidelobes sample_sweep samples: elevation offsets (beamwidths) and their two-way weights (H, V and
    the H-V cross term), each its band's mean pattern per a main-beam sub-beam's 0.25-beamwidth spacing."""
    got = _ANTENNA_CACHE.get(("vertical", kind))
    if got is not None:
        return got
    theta, fh, fv, null = antenna_pattern(kind)
    off, wh, wv, wx = [], [], [], []
    for a, b in zip(SIDELOBE_BANDS[:-1], SIDELOBE_BANDS[1:]):
        m = (theta >= null + a) & (theta < null + b)
        th = theta[m]
        integ = lambda g: float(_trapezoid(g[m], th)) / 0.25                     # noqa: E731
        for sgn in (1.0, -1.0):
            off.append(sgn * (null + 0.5 * (a + b)))
            wh.append(integ(fh ** 4))
            wv.append(integ(fv ** 4))
            wx.append(integ(fh * fh * fv * fv))
    got = tuple(np.asarray(v[:SL_MAX], np.float32) for v in (off, wh, wv, wx))
    _ANTENNA_CACHE[("vertical", kind)] = got
    return got


def sidelobe_kernels(kind: str, nrad: int, elev_deg: float, beamwidth: float):
    """The two-way sidelobe weights (H, V, cross) of each radial offset round a sweep, beyond the main lobe's first
    null (its main lobe is _beam_width's): each radial's mean pattern over its own azimuths, at this elevation."""
    key = ("azimuth", kind, nrad, round(elev_deg, 2), round(beamwidth, 3))
    got = _ANTENNA_CACHE.get(key)
    if got is not None:
        return got
    theta, fh, fv, null = antenna_pattern(kind)
    daz = 360.0 / nrad
    k = np.minimum(np.arange(nrad), nrad - np.arange(nrad)).astype(np.float64)
    sub = (np.arange(9) + 0.5) / 9.0 - 0.5
    ang = np.abs(k[:, None] + sub[None, :]) * daz * math.cos(math.radians(elev_deg)) / beamwidth   # beamwidths
    out = []
    for g in (fh ** 4, fv ** 4, fh * fh * fv * fv):
        w = np.interp(ang, theta, g, right=0.0) * (ang >= null)
        out.append(w.mean(axis=1))
    got = tuple(np.asarray(o, np.float32) for o in out)
    _ANTENNA_CACHE[key] = got
    return got


def add_azimuth_sidelobes(acc, raw, aH, aV, aX, radar: Radar, cut: Cut) -> None:
    """The echo the sweep's other radials send back through the antenna's sidelobes across azimuth, added to the
    beam's sums (in place): each radial's own sums (``raw``: one radial, before _beam_width), attenuated along it,
    convolved round the sweep."""
    import cupy as cp
    nrad = acc.shape[0]
    kh, kv, kx = sidelobe_kernels(radar.kind, nrad, cut.elev, radar.beamwidth)
    if float(max(kh.max(), kv.max())) < 1.0e-12:
        return
    spec = [cp.asarray(np.fft.rfft(k).real, dtype=cp.float32)[:, None] for k in (kh, kv, kx)]
    for c, att, sp in ((1, aH, 0), (4, aH, 0), (5, aH, 0), (7, aH, 0), (2, aV, 1), (3, aX, 2)):
        x = raw[..., c] * att
        acc[..., c] += cp.fft.irfft(cp.fft.rfft(x, axis=0) * spec[sp], n=nrad, axis=0).astype(cp.float32)


# Three-body scatter spikes (the hail spike, the flare echo; Zrnic 1987, Lemon 1998, Zrnic et al. 2010).  Part of the
# beam that strikes a hail core is scattered down to the ground, which scatters some back up to the core, which sends
# some of that to the radar: the radar hears it late, as a weak spike straight downrange of the core.  The ground
# first returns it from right under the core (the extra path is the core's height h), then from a widening ring
# around that point, at apparent range r_core + rho for ring points rho from the core.  At each apparent range:
# * the core's scattering, down and back up, twice: (N sigma)^2 of its N stones per m3 of diameter D (N from the
#   core's Z and D), their side scattering against their backscatter by their size against the wavelength (a
#   Henyey-Greenstein phase function, forward-peaked for big stones: the spike's far end is the stones' forward
#   scatter toward ground ahead of the core, so big hail and short wavelengths throw longer ones), over the core's
#   depth along the radial and the beam's cross-section (wider far out, up to the core's width);
# * the ground's backscatter at the ring's incidence angle (ground_sigma0: a Kirchhoff quasi-specular peak under the
#   core, Lambertian far out), over the ring's area against the spreading both ways (rho^-3);
# * the polarization: the beam's H field scatters fully toward the ground, its V field hardly at all straight down
#   (a dipole does not radiate along its axis), more as the ring widens: ZDR very high at the spike's start, falling
#   (negative far out), its CC the patterns' correlation over the ring (TBSS_DECOR for the multiple paths), a little
#   depolarized by the ground (TBSS_DEPOL); big stones scatter less like dipoles (Mie);
# * the Doppler shift: the stones fall toward the ground ring, shortening the path both ways, so the spike reads the
#   core's radial velocity less the hail's fall speed x sin(depression) -- strongly inbound at its start, near the
#   core's own far out -- with a wide spectrum (the ring's spread of motions);
# * attenuation: the path to the core and back (wavelength-dependent: attenuation_coefficients), and the hail shaft
#   under it down and up, so a C band's spike is weaker and a DOW's (X band) rarely survives at all.
# The ring is averaged over TBSS_PHI directions, the core's height over the beam's depth (its bottom answers first).
# Each radial throws one spike per hail core (TBSS_CORES, local maxima TBSS_SEP apart), each independent, added in
# power to the echo already there (rain beyond the core swamps it).  TBSS_K sets the scale: a 65 dBZ core of 4 cm
# hail 6 km up 60 km out throws a ~20 dBZ spike at S band, seen for ~10-15 km; a 60 dBZ core of 2.5 cm a few km.
TBSS_ZMIN = 50.0                  # dBZ: weaker cores throw nothing worth computing
TBSS_DMIN = 5.0                   # mm: hail, not rain
TBSS_CORES = 3                    # spikes per radial at most
TBSS_SEP = 1500.0                 # m: cores along a radial at least this far apart
TBSS_REACH = 50000.0              # m past the core computed
TBSS_PHI = 12
TBSS_K = 1.7e-10
TBSS_DEPOL = 0.08
TBSS_DECOR = 0.85
GROUND = (0.4, 0.35, 0.2)         # the ground under the core: |Fresnel|^2, rms slope, Lambertian backscatter


def ground_sigma0(sin_psi):
    """The ground's backscatter cross-section per area, seen from a point above at depression angle psi (sin psi =
    the cosine of the incidence angle): a quasi-specular peak under the point, a Lambertian floor."""
    import cupy as cp
    r2, s, diffuse = GROUND
    c2 = cp.maximum(sin_psi * sin_psi, 1.0e-4)
    tan2 = (1.0 - c2) / c2
    return r2 * cp.exp(-tan2 / (s * s)) / (s * s * c2 * c2) + diffuse * cp.sqrt(c2)


def _hg(mu, g):
    return (1.0 - g * g) / (1.0 + g * g - 2.0 * g * mu) ** 1.5


def three_body_spikes(cut: Cut, radar: Radar, Z, vel, sw, dh, ahi, kdp, pia_h, pia_dp) -> dict | None:
    """The three-body scatter spikes of one cut, from its beam's echo before attenuation: Z (linear), its velocity,
    spectrum width, hail size (mm), hail attenuation index and KDP (this wavelength), and the path's two-way
    attenuation (dB, H and differential).  Returns their power at each gate (zh, zv, rz = rho sqrt(zh zv), vz = zh v,
    v2z = zh (v^2 + var)), or None."""
    import cupy as cp
    from cupyx.scipy import ndimage
    nrad, ng = Z.shape
    gate = cut.gate
    zdb = 10.0 * cp.log10(cp.maximum(Z, 1.0e-10)) + 1.0e-5 * cp.arange(ng, dtype=cp.float32)[None, :]
    nw = max(2, int(round(TBSS_SEP / gate)))
    peak = ndimage.maximum_filter1d(zdb, size=2 * nw + 1, axis=1, mode="constant", cval=-99.0)
    cand = (zdb >= TBSS_ZMIN) & (zdb >= peak) & (dh >= TBSS_DMIN)
    if not bool(cand.any()):
        return None
    score = cp.where(cand, zdb, -999.0)
    order = cp.argsort(-score, axis=1)[:, :TBSS_CORES]
    ray, slot = cp.nonzero(cp.take_along_axis(score, order, axis=1) > -999.0)
    g = order[ray, slot]
    lam = cut.wavelength
    el = math.radians(cut.elev)
    se, ce = math.sin(el), math.cos(el)
    bw = math.radians(radar.beamwidth)
    r_c = cut.first + g.astype(cp.float32) * gate
    hc = cp.sqrt(r_c * r_c + KE_RE * KE_RE + 2.0 * r_c * KE_RE * se) - KE_RE + radar.tower_m
    zc, dc = Z[ray, g], dh[ray, g]
    vc, swc = vel[ray, g], sw[ray, g]
    # the core's depth along the radial: its gates within 6 dB of its peak
    win = cp.clip(g[:, None] + cp.arange(-nw, nw + 1)[None, :], 0, ng - 1)
    depth = (zdb[ray[:, None], win] >= zdb[ray, g][:, None] - 6.0).sum(axis=1).astype(cp.float32) * gate
    # its stones: N per m3 of an exponential whose largest (~7 / lambda) are dc, holding the core's Z
    slope = 7.0 / dc
    nt = zc * slope ** 6 / 720.0
    x = math.pi * dc * 1.0e-3 / lam                       # size parameter
    ghg = cp.clip(0.25 * x, 0.0, 0.6)
    side = (1.0 + ghg) ** 3 / (1.0 + ghg * ghg) ** 1.5    # side scatter / backscatter
    eta = nt * (zc / nt) * side                           # the core's side scattering per volume (Z units)
    mie = cp.clip((x - 0.5) / 2.0, 0.0, 0.7)
    alpha, beta, hail = attenuation_coefficients(lam)
    shaft = cp.minimum(hc, 3000.0) / 1000.0                # km of hail shaft, down and back up, half as dense
    loss_h = pia_h[ray, g] + shaft * (hail * ahi[ray, g] + alpha * kdp[ray, g])
    loss_v = loss_h + pia_dp[ray, g] + shaft * (beta * kdp[ray, g] + HAIL_ADP * hail * ahi[ray, g])
    area = cp.minimum(r_c * bw, 4000.0) ** 2
    size2 = (0.5 * cp.maximum(depth, cp.sqrt(area))) ** 2
    base = TBSS_K * eta * eta * area * depth
    vt = 12.4 * cp.sqrt(dc / 10.0) * cp.exp(hc / 17000.0)  # m/s: the stones' fall speed aloft
    nwin = int(math.ceil(TBSS_REACH / gate))
    off = cp.arange(1, nwin + 1, dtype=cp.float32)[None, :]
    dist = off * gate                                       # m of apparent range past the core
    spread = 0.35 * r_c * bw
    zh = cp.zeros((ray.size, nwin), cp.float32)
    zv, rz, vz, v2z = (cp.zeros_like(zh) for _ in range(4))
    for dh_, wgt in ((-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)):
        hs = cp.maximum(hc + dh_ * spread, 200.0)[:, None]
        on = dist >= hs
        rho = cp.maximum(dist, hs)
        sp = hs / rho
        cp_ = cp.sqrt(cp.maximum(1.0 - sp * sp, 0.0))
        ph = cp.zeros_like(rho)
        pv = cp.zeros_like(rho)
        px = cp.zeros_like(rho)
        for j in range(TBSS_PHI):
            phi = (j + 0.5) * 2.0 * math.pi / TBSS_PHI
            c, s = math.cos(phi), math.sin(phi)
            p = _hg(ce * cp_ * c - se * sp, ghg[:, None]) / _hg(0.0, ghg[:, None])
            h = 1.0 - (cp_ * s) ** 2
            ev = -se * cp_ * c - ce * sp
            v = 1.0 - ev * ev
            v = (1.0 - mie[:, None]) * v + mie[:, None] * h
            p2 = p * p
            ph += p2 * h * h
            pv += p2 * v * v
            px += p2 * h * v
        H = (1.0 - TBSS_DEPOL) * ph + TBSS_DEPOL * pv
        V = (1.0 - TBSS_DEPOL) * pv + TBSS_DEPOL * ph
        X = (1.0 - TBSS_DEPOL) * px
        # the core is not a point: at ranges no bigger than itself its parts are spread over the distances
        geo_ = base[:, None] * ground_sigma0(sp) / (rho * rho + size2[:, None]) ** 1.5 / TBSS_PHI
        zhs = cp.where(on, geo_ * H * (10.0 ** (-0.1 * loss_h))[:, None], 0.0)
        zvs = cp.where(on, geo_ * V * (10.0 ** (-0.1 * loss_v))[:, None], 0.0)
        cc = TBSS_DECOR * X / cp.sqrt(cp.maximum(H * V, 1.0e-30))
        vs = vc[:, None] - vt[:, None] * sp
        var = swc[:, None] ** 2 + 0.5 * cp_ * cp_ * (vc[:, None] ** 2 + 225.0) + (0.3 * vt[:, None] * sp) ** 2
        zh += wgt * zhs
        zv += wgt * zvs
        rz += wgt * cc * cp.sqrt(zhs * zvs)
        vz += wgt * zhs * vs
        v2z += wgt * zhs * (vs * vs + var)
    gg = g[:, None] + off.astype(g.dtype)
    keep = (gg < ng) & (zh > 1.0e-3)
    if not bool(keep.any()):
        return None
    flat = (ray[:, None] * ng + gg)[keep]
    return {k: cp.bincount(flat, weights=a[keep], minlength=nrad * ng).reshape(nrad, ng).astype(cp.float32)
            for k, a in (("zh", zh), ("zv", zv), ("rz", rz), ("vz", vz), ("v2z", v2z))}


# Range folding (the purple "RF" of a Doppler scan).  A Doppler cut's high PRF has a short unambiguous range
# (Cut.unamb_m: ~120-150 km for a WSR-88D's Doppler cuts, ~90-110 km for a TDWR), so echoes a whole number
# of unambiguous ranges apart arrive at the same time and overlay.  As the RDA does with its long-range
# surveillance scan, the strongest of them (in received power, Z / r^2) keeps its velocity if it beats every
# other one there by RF_TOVER; the others -- and all of them when none does -- are flagged range folded.
# Distant storms thus show as purple arcs and rings closer in, at their range minus the unambiguous range.
# Phase coding on the split cuts (SZ-2) recovers more of the second trip: a lower threshold there.
RF_TOVER = {"dop": 3.0, "both": 6.0}      # dB


def range_fold(radar: Radar, cut: Cut, data: dict) -> None:
    """The range-folded gates of a Doppler cut (data["_rf"]), from its echoes out to Cut.n_far."""
    import cupy as cp
    if cut.kind not in ("dop", "both") or not cut.n_dop:
        return
    ref, has = data["REF"], data["_has"]
    nrad, ng = ref.shape
    ra = max(int(round(cut.unamb_m / cut.gate)), 1)              # gates per unambiguous range
    trips = -(-ng // ra)
    if trips < 2:
        return
    r = (cut.first + cp.arange(ng, dtype=cp.float32) * cut.gate)[None, :]
    p = cp.where(has, 10.0 * cp.log10(cp.maximum(10.0 ** (0.1 * ref) / (r * r), 1e-30)), -999.0)
    pad = cp.full((nrad, trips * ra), -999.0, dtype=cp.float32)
    pad[:, :ng] = p
    pt = pad.reshape(nrad, trips, ra)                             # the trips that overlay at each apparent gate
    order = cp.sort(pt, axis=1)
    best, second = order[:, -1:, :], order[:, -2:-1, :]
    keep = (pt >= best) & (best - second >= RF_TOVER.get(cut.kind, 5.0))
    rf = (pt > -999.0) & ~keep & (second > -999.0)
    rf = rf.reshape(nrad, trips * ra)[:, :ng]
    data["_rf"] = rf & (cp.arange(ng)[None, :] < cut.n_dop)


def encode(radar: Radar, cut: Cut, data: dict) -> dict:
    """uint8/uint16 Level II codes per moment for this cut's kind."""
    import cupy as cp

    has = data["_has"] & (data["REF"] >= radar.floor_dbz)
    if "_contam" in data:                        # the clutter layer keeps its weak gates (to -30 dBZ)
        has = has | (data["_has"] & data["_contam"])
    ngate = data["_ngate"]
    if cut.kind == "surv":
        names = ["REF", "ZDR", "PHI", "RHO"]
    elif cut.kind == "dop":
        names = ["REF", "VEL", "SW"]
    else:
        names = ["REF", "VEL", "SW", "ZDR", "PHI", "RHO"]
    if not radar.dualpol:
        names = [m for m in names if m in ("REF", "VEL", "SW")]
    legacy = radar.kind == "legacy"
    if legacy and cut.kind == "dop":                # a legacy split cut's Doppler sweep: velocity only
        names = ["VEL", "SW"]
    rf = data.get("_rf")
    out = {}
    for m in names:
        scale, offset, bits = MOMENTS[m]
        val = data[m]
        ng = ngate if m == "REF" else (min(ngate, cut.n_dop) if m in ("VEL", "SW") else min(ngate, DOP_NGATES))
        v = val[:, :ng]
        h = has[:, :ng]
        rfm = rf[:, :ng] if rf is not None else None
        if legacy and m == "REF":                   # 1 km gates (legacy_ref)
            v, h = legacy_ref(v, h)
            ng = v.shape[1]
        if legacy and m in ("VEL", "SW"):           # from -375 m (LEGACY_DOP_FIRST): empty gates in front
            pad = int(round((REF_FIRST - LEGACY_DOP_FIRST) / REF_GATE))
            keep = min(ng, LEGACY_N_DOP - pad)
            v = cp.concatenate([cp.zeros((v.shape[0], pad), v.dtype), v[:, :keep]], axis=1)
            h = cp.concatenate([cp.zeros((h.shape[0], pad), bool), h[:, :keep]], axis=1)
            if rfm is not None:
                rfm = cp.concatenate([cp.zeros((rfm.shape[0], pad), bool), rfm[:, :keep]], axis=1)
            ng = pad + keep
        if m == "VEL" and radar.alias:
            vn = cut.nyquist
            v = cp.mod(v + vn, 2.0 * vn) - vn
        # dealiased velocity in 1 m/s steps (+-127 m/s, 284 mph) in every sweep of the volume, and message 5
        # says so (level2.encode_volume); 0.5 m/s steps saturated at +-63.5 (142 mph).  Switching only single
        # sweeps made GR2Analyst drop their velocity, so frames lost velocity at random tilts
        if m == "VEL" and not radar.alias:
            scale = VEL_DEALIASED_SCALE
        hi = 255 if bits == 8 else 1023
        code = cp.clip(cp.rint(v * scale + offset), 2, hi)
        code = cp.where(h, code, 0)
        if rfm is not None and m in ("VEL", "SW"):
            code = cp.where(rfm[:, :ng], 1, code)            # range folded: Level II's RF code
        arr = code.astype(cp.uint16 if bits == 16 else cp.uint8)
        host = cp.asnumpy(arr)
        if bits == 16:
            host = host.astype(">u2")
        out[m] = (host, ng, bits, scale, offset)
    return out
