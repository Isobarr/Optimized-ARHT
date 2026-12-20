"""Polarimetric scattering of the model's hydrometeors, tabulated for the radars' fields (radar.radar_fields).

Each species is a size distribution of spheroids, every size bin integrated with its own shape, orientation and
dielectric factor, and tabulated against the distribution's median volume diameter D0 and one more state:

* rain: gamma (mu = 2) of oblate drops (Brandes et al. 2002's axis ratios, canting 7 deg); the state is how far a
  supercooled distribution has frozen from its small end (ZETA): above the 0 C level a lofted drop freezes in a time
  that grows as D^2, so the small drops go first and the big ones carry a ZDR column up into the updraft (Kumjian
  et al. 2014).  The liquid mass stays the scheme's: the table's distribution keeps it.
* snow: exponential aggregates (100 kg/m3, axis ratio 0.65, canting 35 deg); the state is the melted mass fraction
  through the melting layer: the water soaks the flakes, raises their dielectric factor and collapses them into
  drops, so ZDR rises and rho_hv dips in the bright band (shape diversity at half-melted) and both recover below.
* rimed ice (graupel and hail): exponential, density 400 kg/m3 for graupel to 900 for hail past 1 cm, tumbling
  (canting 40 deg, axis ratio 0.8 past 1 cm); the state is the depth it has fallen below the 0 C level (MELT_DZ):
  stones melt from the small end (a stone needs ~2.5 km of fall per cm^2 of diameter), small ones turn into big
  oblate drops (the high ZDR of melting small hail), stones past 9 mm keep at most the water Rasmussen & Heymsfield
  (1987) let them hold and shed the rest (their torus; the shed drops are the scheme's rain: the KDP foot).
  Wet growth above the 0 C level reads as the same water coat (radar.WETGROW_DZ).  Stones past ~2 cm decorrelate
  (rho_hv down to ~0.75), giant ones scatter as Mie particles: ZDR slightly negative and less echo than Rayleigh.

Zh, Zv, the co-polar correlation's numerator and KDP follow Ryzhkov et al. (2011)'s angular moments for a Gaussian
canting distribution, Rayleigh scattering by spheroids (polarizabilities from the depolarization factors) at S band
(10.71 cm), Maxwell Garnett mixing for porous and wet ice.  Every table is per unit intercept N0, normalized by the
power of D0 the integral grows with, so it interpolates smoothly.  The radar's own wavelength scales KDP and its
attenuation afterwards (radar.attenuation_coefficients).
"""
from __future__ import annotations

import math

import numpy as np

LAMBDA_S = 0.1071                  # m: the tables' wavelength (WSR-88D)
KW2 = 0.93                         # |K_w|^2 the radar's reflectivity is calibrated to
RHO_ICE = 917.0
RHO_SNOW = 100.0                   # kg/m3: the schemes' snow (radar_fields' exponential)
MU = {"rain": 2.0, "snow": 0.0, "rime": 0.0}

# the tables' grids: ln D0 (mm) evenly from D0_RANGE[0] to [1], N_D0 points; the second state's values
N_D0 = 48
D0_RANGE = {"rain": (0.15, 6.0), "snow": (0.2, 40.0), "rime": (0.2, 80.0)}
ZETA = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)                 # rain: freezing (1 mm drops' e-folds)
MELT_FRAC = tuple(np.round(np.linspace(0.0, 1.0, 11), 2))          # snow: melted mass fraction
MELT_DZ = (0.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5500.0, 7000.0)   # rime: m
STATES = {"rain": ZETA, "snow": MELT_FRAC, "rime": MELT_DZ}

HAIL_MELT_H = 2500.0               # m of fall below 0 C that melts a 1 cm stone (scales as D^2)
SHED_D = 9.0                       # mm: bigger stones shed their meltwater past the critical amount
_KDP_C = (180.0 / math.pi) * 1.0e3 * (math.pi ** 2 / (6.0 * LAMBDA_S)) * 1.0e-9   # deg/km per mm^3 per m^3


def water_eps(T: float, f_ghz: float = 2.8) -> complex:
    """Relative permittivity of liquid water (Liebe et al. 1991's double Debye), e' + i e''."""
    th = 300.0 / T - 1.0
    e0 = 77.66 + 103.3 * th
    e1 = 0.0671 * e0
    g1 = 20.20 - 146.4 * th + 316.0 * th * th
    g2 = 39.8 * g1
    return complex(e0 - f_ghz * ((e0 - e1) / (f_ghz + 1j * g1) + (e1 - 3.52) / (f_ghz + 1j * g2)))


EPS_ICE = complex(3.17, 0.0009)
EPS_WATER = water_eps(278.15)


def mg(eps_m, eps_i, f):
    """Maxwell Garnett: inclusions eps_i at volume fraction f in a matrix eps_m."""
    y = (eps_i - eps_m) / (eps_i + 2.0 * eps_m)
    return eps_m * (1.0 + 2.0 * f * y) / (1.0 - f * y)


def wet_eps(eps_dry, f_water_vol, w_mass):
    """A wet particle: water inclusions in the ice (little water) blended into ice in a water matrix (much)."""
    a = mg(eps_dry, EPS_WATER, f_water_vol)
    b = mg(EPS_WATER, eps_dry, 1.0 - f_water_vol)
    return (1.0 - w_mass) * a + w_mass * b


def depolarization(gamma):
    """The spheroid's depolarization factor along its symmetry axis (axis ratio gamma = c / a, < 1 oblate)."""
    g = np.asarray(gamma, dtype=np.float64)
    out = np.full(g.shape, 1.0 / 3.0)
    ob = g < 0.999
    f = np.sqrt(np.maximum(1.0 / np.maximum(g, 1e-3) ** 2 - 1.0, 1e-12))
    out = np.where(ob, (1.0 + f * f) / (f * f) * (1.0 - np.arctan(f) / f), out)
    pr = g > 1.001
    e = np.sqrt(np.clip(1.0 - 1.0 / np.maximum(g, 1.0) ** 2, 1e-12, 1.0 - 1e-9))
    lp = (1.0 - e * e) / (e * e) * (-1.0 + np.log((1.0 + e) / (1.0 - e)) / (2.0 * e))
    return np.where(pr, lp, out)


def rain_axis_ratio(d_mm):
    """Brandes et al. (2002): a raindrop's axis ratio by its equivalent diameter (mm)."""
    d = np.asarray(d_mm, dtype=np.float64)
    g = 0.9951 + 0.0251 * d - 0.03644 * d ** 2 + 0.005303 * d ** 3 - 0.0002492 * d ** 4
    return np.where(d < 0.5, 1.0, np.clip(g, 0.5, 1.0))


def angular_moments(sigma_deg):
    """Ryzhkov et al. (2011)'s A1..A5, A7 for a Gaussian canting distribution of width sigma (deg)."""
    r = np.exp(-2.0 * np.radians(np.asarray(sigma_deg, dtype=np.float64)) ** 2)
    c = 3.0 / 8.0 + 0.5 * r + r ** 4 / 8.0
    return (0.25 * (1.0 + r) ** 2, 0.25 * (1.0 - r * r), c * c, (3.0 / 8.0 - 0.5 * r + r ** 4 / 8.0) * c,
            c * (1.0 - r ** 4) / 8.0, 0.5 * r * (1.0 + r))


def bins(d_mm, eps, gamma, sigma_deg, rho_irr=1.0):
    """Per particle of equivalent diameter d (mm): Zh, Zv and the co-polar correlation's numerator (mm^6, as a water
    sphere's D^6 reads) and KDP (deg/km per particle per m^3)."""
    la = depolarization(gamma)
    lb = 0.5 * (1.0 - la)
    a = (eps - 1.0) / (1.0 + la * (eps - 1.0))           # along the symmetry axis (vertical when not canted)
    b = (eps - 1.0) / (1.0 + lb * (eps - 1.0))           # across it (horizontal)
    A1, A2, A3, A4, A5, A7 = angular_moments(sigma_deg)
    d6 = np.asarray(d_mm, dtype=np.float64) ** 6 / (9.0 * KW2)
    dif = b - a
    bb = np.abs(b) ** 2
    cr = np.conj(b) * dif
    zh = d6 * (bb - 2.0 * cr.real * A2 + np.abs(dif) ** 2 * A4)
    zv = d6 * (bb - 2.0 * cr.real * A1 + np.abs(dif) ** 2 * A3)
    zx = d6 * (bb + np.abs(dif) ** 2 * A5 - cr * A1 - np.conj(cr) * A2).real * rho_irr
    kdp = _KDP_C * np.asarray(d_mm, dtype=np.float64) ** 3 * dif.real * A7
    return zh, zv, zx, kdp


def _rain_bins(d, zeta):
    """Rain drops; ``zeta``: the freezing of a supercooled distribution (the share of each size still liquid)."""
    eps = water_eps(273.15 if zeta > 0 else 283.15)
    zh, zv, zx, kdp = bins(d, eps, rain_axis_ratio(d), 7.0, 1.0 - 0.004 * np.clip((d - 3.0) / 3.0, 0.0, 1.0))
    alive = np.exp(-zeta / np.maximum(d, 1e-3) ** 2)
    return zh, zv, zx, kdp, alive, d ** 3


def _snow_bins(d, fm):
    """Aggregates of diameter d (mm, 100 kg/m3) with ``fm`` of their mass melted."""
    rho = RHO_SNOW + (1000.0 - RHO_SNOW) * fm * fm                # water fills the pores, then the flake collapses
    de = d * (RHO_SNOW / rho) ** (1.0 / 3.0)
    phi_w = fm * rho / 1000.0
    phi_i = (1.0 - fm) * rho / RHO_ICE
    dry = mg(complex(1.0, 0.0), EPS_ICE, np.clip(phi_i / np.maximum(1.0 - phi_w, 1e-6), 0.0, 1.0))
    eps = wet_eps(dry, phi_w, fm) if fm > 0 else dry
    gamma = 0.65 + (rain_axis_ratio(de) - 0.65) * fm
    sigma = 35.0 * (1.0 - fm) + 8.0 * fm
    rho_irr = 0.997 - 0.06 * math.sin(math.pi * fm)                # wet flakes of every shape, half-melted
    zh, zv, zx, kdp = bins(de, eps, gamma, sigma, rho_irr)
    return zh, zv, zx, kdp, np.ones_like(d), RHO_SNOW * d ** 3


def rime_density(d):
    return 400.0 + 500.0 * np.clip((np.asarray(d) - 2.0) / 8.0, 0.0, 1.0)


def _rime_bins(d, dz):
    """Graupel and hail of dry diameter d (mm) that have fallen ``dz`` m below the 0 C level."""
    rho = rime_density(d)
    m_g = rho / 1000.0 * math.pi * (d / 10.0) ** 3 / 6.0          # g
    fmelt = np.clip(dz / np.maximum(HAIL_MELT_H * (d / 10.0) ** 2, 30.0), 0.0, 1.0)
    fmax = (0.268 + 0.1389 * m_g) / (m_g + 0.268 + 0.1389 * m_g)
    big = d >= SHED_D
    fw = np.where(big, np.minimum(fmelt, fmax), fmelt)             # of the stone's original mass
    ice = 1.0 - fmelt
    w_c = fw / np.maximum(ice + fw, 1e-9)                          # water share of what is left
    v_ice = ice / rho                                              # volumes per unit original mass
    v = np.maximum(v_ice, ice / RHO_ICE + fw / 1000.0)             # the water soaks the pores first
    de = d * (np.maximum(v, 1e-12) * rho) ** (1.0 / 3.0)
    phi_w = np.clip(fw / 1000.0 / np.maximum(v, 1e-12), 0.0, 1.0)
    dry = mg(EPS_ICE, complex(1.0, 0.0), 1.0 - rho / RHO_ICE)
    eps = np.where(w_c > 0, wet_eps(dry, phi_w, w_c), dry)
    eps = np.where(fmelt >= 1.0, EPS_WATER, eps)
    g_dry = 1.0 - 0.02 * np.minimum(d, 10.0)
    g_small = g_dry + (rain_axis_ratio(de) - g_dry) * fmelt
    g_big = g_dry - 0.1 * fw / np.maximum(fmax, 1e-3)
    gamma = np.where(big, g_big, g_small) + 0.3 * np.clip((d - 35.0) / 30.0, 0.0, 1.0)   # giant: Mie, ZDR < 0
    wet = fw / np.maximum(np.where(big, fmax, 1.0), 1e-3)
    sigma = np.where(big, 40.0 - 10.0 * wet, 40.0 * (1.0 - fmelt) + 7.0 * fmelt)
    rho_irr = np.where(big, 1.0 - (0.15 + 0.10 * wet) * np.clip((d - 10.0) / 35.0, 0.0, 1.0), 0.995)
    zh, zv, zx, kdp = bins(de, eps, gamma, sigma, rho_irr)
    mie = 1.0 / (1.0 + (d / 50.0) ** 4)                            # Rayleigh overstates the biggest stones
    return zh * mie, zv * mie, zx * mie, kdp, np.ones_like(d), rho * d ** 3


_BINS = {"rain": _rain_bins, "snow": _snow_bins, "rime": _rime_bins}
_X = np.geomspace(0.02, 6.0, 240)                                  # D / D0 integrated over


def table(species: str) -> np.ndarray:
    """(n_state, N_D0, 4) float32: Zh, Zv and the correlation numerator per unit N0 / D0^(7+mu), KDP / D0^(4+mu)."""
    mu = MU[species]
    lo, hi = D0_RANGE[species]
    d0s = np.exp(np.linspace(math.log(lo), math.log(hi), N_D0))
    out = np.zeros((len(STATES[species]), N_D0, 4))
    xw = np.gradient(_X)
    for p, state in enumerate(STATES[species]):
        for j, d0 in enumerate(d0s):
            d = d0 * _X
            n = d ** mu * np.exp(-(3.67 + mu) * _X) * d0 * xw     # N0 = 1 per mm^(1+mu), bin widths dD
            zh, zv, zx, kdp, alive, mass = _BINS[species](d, state)
            keep = (mass * n).sum() / max((mass * n * alive).sum(), 1e-300)   # the scheme's mass, reshaped
            n = n * alive * min(keep, 50.0)
            out[p, j] = ((zh * n).sum() / d0 ** (7 + mu), (zv * n).sum() / d0 ** (7 + mu),
                         (zx * n).sum() / d0 ** (7 + mu), (kdp * n).sum() / d0 ** (4 + mu))
    return out.astype(np.float32)


def reading(species: str, d0: float, state: float = 0.0) -> dict:
    """ZDR (dB), rho_hv and KDP per unit N0 of one distribution: for checking the tables."""
    tab = table(species)
    lo, hi = D0_RANGE[species]
    j = int(round((math.log(d0) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (N_D0 - 1)))
    p = int(np.argmin(np.abs(np.asarray(STATES[species]) - state)))
    zh, zv, zx, kdp = tab[p, j]
    return {"zdr": 10.0 * math.log10(zh / zv), "rho": zx / math.sqrt(zh * zv), "kdp": kdp}
