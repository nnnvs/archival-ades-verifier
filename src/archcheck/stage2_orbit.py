"""Stage 2/3: Pure-Stdlib 10-Body Barycentric (MU_SSB) Orbit & Cold-Start LOOpO Verifier.

Zero third-party dependencies (runs cleanly under ``python3 -I`` with zero
network access). Implements:
  - 10-body Solar System barycentric ephemeris (Sun + 8 planets + Pluto)
    integrated from exact JPL DE441 J2020.0 (MJD 58849.0 TDB) initial states
    using 0.5-day RK4 substeps with 1PN General Relativistic solar correction
    and 2-day cubic Hermite grid interpolation.
  - Analytical lunar offset (EMB -> Earth center) + GMST / IAU 1976 Lieske
    precession topocentric observatory parallax (exact MPC
    ``(lon, rho*cos(phi), rho*sin(phi))``).
  - Exact 1996-2027 UTC -> TAI -> TT -> TDB leap-second conversion.
  - Light-time iteration (1 geometric + 2 emission updates by default) and
    exact ``O - C = (obs - pred)`` residuals.
  - Barycentric J2000 ecliptic Keplerian elements using ``MU_SSB`` (never ``MU_SUN``).
  - Pure-stdlib Levenberg-Marquardt 6-state orbit fitter with cold-start
    initialization and Leave-One-Opposition-Out (LOOpO) blind verification.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .ades_lint import parse_isot_utc_to_mjd

# Exact IAU / JPL DE441 physical constants
AU_KM: float = 149597870.700
R_EARTH_KM: float = 6378.137
R_EARTH_AU: float = R_EARTH_KM / AU_KM
C_AUD: float = 173.14463267424034  # Speed of light [AU / day]
C2_AUD2: float = C_AUD * C_AUD
_AU3_D2: float = (86400.0 ** 2) / (AU_KM ** 3)

# DE441 GMs [AU^3 / day^2] for Sun, Mercury, Venus, EMB, Mars, Jupiter, Saturn, Uranus, Neptune, Pluto
BODY_GMS: tuple[float, ...] = (
    132712440041.279419 * _AU3_D2,            # 0: Sun
    22031.868551 * _AU3_D2,                   # 1: Mercury
    324858.592000 * _AU3_D2,                  # 2: Venus
    (398600.435507 + 4902.800118) * _AU3_D2,  # 3: Earth-Moon Barycenter
    42828.375816 * _AU3_D2,                   # 4: Mars
    126712764.100000 * _AU3_D2,               # 5: Jupiter
    37940584.841800 * _AU3_D2,                # 6: Saturn
    5794556.400000 * _AU3_D2,                 # 7: Uranus
    6836527.100580 * _AU3_D2,                 # 8: Neptune
    975.500000 * _AU3_D2,                     # 9: Pluto-Charon barycenter
)
MU_SUN: float = BODY_GMS[0]
MU_SSB: float = sum(BODY_GMS)
EARTH_MOON_RATIO: float = 81.300568  # M_Earth / M_Moon
F_EMB_TO_EARTH: float = 1.0 / (1.0 + EARTH_MOON_RATIO)

OBLIQ_J2000_RAD: float = math.radians(23.43929111111111)
COS_EPS: float = math.cos(OBLIQ_J2000_RAD)
SIN_EPS: float = math.sin(OBLIQ_J2000_RAD)

# JPL DE441 J2020.0 (JD 2458849.5 = MJD 58849.0 TDB) ICRF barycentric [x,y,z,vx,vy,vz] [AU, AU/d]
DE441_EPOCH_MJD_TDB: float = 58849.0
_DE441_J2020_STATES: tuple[tuple[float, ...], ...] = (
    (-0.0037993313783058, 0.006816525546496365, 0.002980528343881298,
     -8.352233363083752e-06, -1.918432572992932e-06, -5.806722673378518e-07),
    (-0.06713420785777928, -0.403332543166992, -0.2095528272996449,
     0.02221981553521579, -0.001314626754079099, -0.003005948806975192),
    (0.7194009686571591, 0.07134266008049998, -0.0137454008235211,
     -0.001555617777533385, 0.01827721732555048, 0.008322040367558846),
    (-0.1701134000872553, 0.895977296677616, 0.3884308863819538,
     -0.01724580086614045, -0.002731457054526328, -0.00118378479381635),
    (-1.323906936674998, -0.8113509492971227, -0.3366656279024505,
     0.00831250248744747, -0.009396546466995163, -0.004534217198527753),
    (0.5223477887562061, -4.768939342603247, -2.056848416555082,
     0.007415981355327429, 0.00109066291484583, 0.0002870017297760139),
    (3.793443521482915, -8.51895546893898, -3.682131440039694,
     0.004855052836243085, 0.002013090807527179, 0.0006223973618124018),
    (16.22169796990941, 10.51366073491788, 4.375266734418972,
     -0.002288542754991213, 0.002769113274282612, 0.001245162304041193),
    (29.23901386508957, -5.619011848916111, -3.027842101883435,
     0.0006463549108605481, 0.002862613999568228, 0.001155592546099229),
    (12.97292210166029, -28.61699616408994, -12.83918717014244,
     0.002972045171077338, 0.0008524649009350563, -0.0006294471013266603),
)

# Exact UTC -> TAI leap-second table (1996-2027)
_LEAP_TABLE: tuple[tuple[float, float], ...] = (
    (50083.0, 30.0),  # 1996-01-01
    (50630.0, 31.0),  # 1997-07-01
    (51179.0, 32.0),  # 1999-01-01
    (53736.0, 33.0),  # 2006-01-01
    (54832.0, 34.0),  # 2009-01-01
    (56109.0, 35.0),  # 2012-07-01
    (57204.0, 36.0),  # 2015-07-01
    (57754.0, 37.0),  # 2017-01-01
)

# Built-in MPC observatory parallax table: code -> (lon_deg, rho_cos_phi, rho_sin_phi)
BUILTIN_OBSCODES: dict[str, tuple[float, float, float]] = {
    "500": (0.0, 0.0, 0.0),
    "W84": (289.19358, 0.865572, -0.499793),
    "X05": (289.25058, 0.864981, -0.500958),
    "568": (204.5278, 0.94171, 0.33725),
    "F51": (203.74409, 0.936241, 0.351543),
    "F52": (203.74409, 0.936239, 0.351545),
    "T09": (204.52396, 0.941711, 0.337239),
    "695": (248.40533, 0.849504, 0.526425),
    "645": (254.17942, 0.841945, 0.538563),
    "I41": (243.14022, 0.836322, 0.546875),
    "G96": (249.21128, 0.845107, 0.533611),
    "703": (249.26736, 0.845311, 0.533211),
    "G37": (248.57779, 0.8229, 0.566927),
    "M22": (20.81033, 0.845561, -0.532616),
    "W68": (289.23502, 0.862845, -0.504269),
    "807": (289.1941, 0.8656, -0.4998),
    "309": (289.59569, 0.909943, -0.414336),
    "261": (243.14022, 0.836325, 0.546877),
    "T05": (203.74299, 0.936236, 0.351547),
    "T08": (204.42395, 0.94329, 0.332467),
    "V00": (248.39981, 0.849456, 0.526492),
    "V06": (249.26745, 0.845313, 0.533209),
    "E12": (149.0642, 0.85563, -0.51621),
    "Q62": (149.06442, 0.855629, -0.516206),
    "K91": (20.81019, 0.845561, -0.532618),
    "K92": (20.81004, 0.845561, -0.532618),
    "K93": (20.81011, 0.84556, -0.53262),
    "950": (342.1176, 0.87764, 0.47847),
    "Z20": (342.1217, 0.87763, 0.4785),
}


def load_obscodes_html(path: str | Path) -> dict[str, tuple[float, float, float]]:
    """Load MPC ``ObsCodes.html`` parallax constants merged over built-in codes."""
    obs = dict(BUILTIN_OBSCODES)
    with Path(path).open("r", encoding="ascii", errors="ignore") as f:
        for line in f:
            if len(line) < 30 or line.startswith("<") or line.startswith("Code"):
                continue
            code = line[0:3].strip()
            lon_s, rcos_s, rsin_s = line[4:13].strip(), line[13:21].strip(), line[21:30].strip()
            if code and lon_s and rcos_s and rsin_s:
                try:
                    obs[code] = (float(lon_s), float(rcos_s), float(rsin_s))
                except ValueError:
                    pass
    return obs


def utc_mjd_to_tdb_mjd(mjd_utc: float) -> float:
    """Convert UTC MJD to TDB MJD (exact leap seconds 1996-2027, < 0.1 ms)."""
    tai_minus_utc = 29.0
    for mjd_cut, ls in _LEAP_TABLE:
        if mjd_utc >= mjd_cut:
            tai_minus_utc = ls
    tt_mjd = mjd_utc + (tai_minus_utc + 32.184) / 86400.0
    g = math.radians(357.53 + 0.98560028 * (tt_mjd - 51544.5))
    tdb_minus_tt = (0.001658 * math.sin(g) + 0.000014 * math.sin(2.0 * g)) / 86400.0
    return tt_mjd + tdb_minus_tt


def _moon_geocentric_eq_au(t_tdb: float) -> tuple[float, float, float]:
    """Analytical J2000 equatorial geocentric lunar vector [AU] (Meeus Ch. 47)."""
    T = (t_tdb - 51544.5) / 36525.0
    d2r = math.pi / 180.0
    Lp = (218.3164477 + 481267.88123421 * T) * d2r
    D = (297.8501921 + 445267.1114034 * T) * d2r
    M = (357.5291092 + 35999.0502909 * T) * d2r
    Mp = (134.9633964 + 477198.8675055 * T) * d2r
    F = (93.2720950 + 483202.0175233 * T) * d2r

    lon = Lp + d2r * (
        6.288774 * math.sin(Mp)
        + 1.274027 * math.sin(2.0 * D - Mp)
        + 0.658314 * math.sin(2.0 * D)
        + 0.213618 * math.sin(2.0 * Mp)
        - 0.185116 * math.sin(M)
        - 0.114332 * math.sin(2.0 * F)
        + 0.058793 * math.sin(2.0 * D - 2.0 * Mp)
        + 0.057066 * math.sin(2.0 * D - M - Mp)
        + 0.053322 * math.sin(2.0 * D + Mp)
        + 0.045758 * math.sin(2.0 * D - M)
        - 0.040923 * math.sin(M - Mp)
        - 0.034720 * math.sin(D)
        - 0.030383 * math.sin(M + Mp)
    )
    lat = d2r * (
        5.128122 * math.sin(F)
        + 0.280602 * math.sin(Mp + F)
        + 0.277693 * math.sin(Mp - F)
        + 0.173237 * math.sin(2.0 * D - F)
        + 0.055413 * math.sin(2.0 * D - Mp + F)
        + 0.046271 * math.sin(2.0 * D - Mp - F)
    )
    dist_km = (
        385000.56
        - 20905.355 * math.cos(Mp)
        - 3699.111 * math.cos(2.0 * D - Mp)
        - 2955.968 * math.cos(2.0 * D)
        - 569.925 * math.cos(2.0 * Mp)
        + 246.158 * math.cos(2.0 * D - 2.0 * Mp)
        - 204.586 * math.cos(2.0 * D - M - Mp)
    )
    r_au = dist_km / AU_KM
    lon2000 = lon - d2r * (1.396971278 * T)
    cl = math.cos(lat)
    xe = r_au * cl * math.cos(lon2000)
    ye = r_au * cl * math.sin(lon2000)
    ze = r_au * math.sin(lat)
    return (xe, ye * COS_EPS - ze * SIN_EPS, ye * SIN_EPS + ze * COS_EPS)


def _solar_system_accel(
    pos: list[list[float]], vel: list[list[float]]
) -> tuple[list[float], list[float], list[float]]:
    """Mutual 10-body Newtonian acceleration + 1PN GR solar Schwarzschild term."""
    n = 10
    ax = [0.0] * n
    ay = [0.0] * n
    az = [0.0] * n
    for i in range(n):
        xi, yi, zi = pos[i]
        gi = BODY_GMS[i]
        for j in range(i + 1, n):
            dx = pos[j][0] - xi
            dy = pos[j][1] - yi
            dz = pos[j][2] - zi
            r2 = dx * dx + dy * dy + dz * dz
            inv_r3 = 1.0 / (r2 * math.sqrt(r2))
            fj = BODY_GMS[j] * inv_r3
            fi = gi * inv_r3
            ax[i] += fj * dx
            ay[i] += fj * dy
            az[i] += fj * dz
            ax[j] -= fi * dx
            ay[j] -= fi * dy
            az[j] -= fi * dz

    # 1PN GR solar correction for inner planets (Mercury..Mars)
    gm0 = BODY_GMS[0]
    sx, sy, sz = pos[0]
    svx, svy, svz = vel[0]
    for i in range(1, 5):
        rx = pos[i][0] - sx
        ry = pos[i][1] - sy
        rz = pos[i][2] - sz
        vx = vel[i][0] - svx
        vy = vel[i][1] - svy
        vz = vel[i][2] - svz
        r2 = rx * rx + ry * ry + rz * rz
        r = math.sqrt(r2)
        v2 = vx * vx + vy * vy + vz * vz
        rv = rx * vx + ry * vy + rz * vz
        fac = gm0 / (C2_AUD2 * r2 * r)
        c1 = 4.0 * gm0 / r - v2
        c2 = 4.0 * rv
        ax[i] += fac * (c1 * rx + c2 * vx)
        ay[i] += fac * (c1 * ry + c2 * vy)
        az[i] += fac * (c1 * rz + c2 * vz)
    return ax, ay, az


def _rk4_solar_system_step(pos: list[list[float]], vel: list[list[float]], dt: float) -> None:
    """In-place 4th-order Runge-Kutta step for the 10-body Solar System."""
    ax1, ay1, az1 = _solar_system_accel(pos, vel)
    h2 = 0.5 * dt
    p2 = [[pos[i][0] + h2 * vel[i][0], pos[i][1] + h2 * vel[i][1], pos[i][2] + h2 * vel[i][2]] for i in range(10)]
    v2 = [[vel[i][0] + h2 * ax1[i], vel[i][1] + h2 * ay1[i], vel[i][2] + h2 * az1[i]] for i in range(10)]
    ax2, ay2, az2 = _solar_system_accel(p2, v2)

    p3 = [[pos[i][0] + h2 * v2[i][0], pos[i][1] + h2 * v2[i][1], pos[i][2] + h2 * v2[i][2]] for i in range(10)]
    v3 = [[vel[i][0] + h2 * ax2[i], vel[i][1] + h2 * ay2[i], vel[i][2] + h2 * az2[i]] for i in range(10)]
    ax3, ay3, az3 = _solar_system_accel(p3, v3)

    p4 = [[pos[i][0] + dt * v3[i][0], pos[i][1] + dt * v3[i][1], pos[i][2] + dt * v3[i][2]] for i in range(10)]
    v4 = [[vel[i][0] + dt * ax3[i], vel[i][1] + dt * ay3[i], vel[i][2] + dt * az3[i]] for i in range(10)]
    ax4, ay4, az4 = _solar_system_accel(p4, v4)

    c6 = dt / 6.0
    for i in range(10):
        pos[i][0] += c6 * (vel[i][0] + 2.0 * v2[i][0] + 2.0 * v3[i][0] + v4[i][0])
        pos[i][1] += c6 * (vel[i][1] + 2.0 * v2[i][1] + 2.0 * v3[i][1] + v4[i][1])
        pos[i][2] += c6 * (vel[i][2] + 2.0 * v2[i][2] + 2.0 * v3[i][2] + v4[i][2])
        vel[i][0] += c6 * (ax1[i] + 2.0 * ax2[i] + 2.0 * ax3[i] + ax4[i])
        vel[i][1] += c6 * (ay1[i] + 2.0 * ay2[i] + 2.0 * ay3[i] + ay4[i])
        vel[i][2] += c6 * (az1[i] + 2.0 * az2[i] + 2.0 * az3[i] + az4[i])


class SolarSystemEphemeris:
    """Lazy, auto-expanding 2-day cubic Hermite ephemeris of the 10-body Solar System.

    Uses ``n_substeps=4`` (0.5-day RK4 substeps per 2-day Hermite node) to hold
    numerical RK4 truncation error to ~2 km over 10-year spans (vs ~1500 km at
    2-day steps; residual ~120 km/yr vs full DE441 from unmodeled asteroid-belt
    and quadrupole terms is ~0.005" at 30 AU).
    """

    def __init__(self, step_days: float = 2.0, n_substeps: int = 4) -> None:
        self.step = float(step_days)
        self.n_substeps = max(1, int(n_substeps))
        self._grid: dict[int, tuple[tuple[tuple[float, float, float], ...], tuple[tuple[float, float, float], ...]]] = {}
        p0 = tuple((r[0], r[1], r[2]) for r in _DE441_J2020_STATES)
        v0 = tuple((r[3], r[4], r[5]) for r in _DE441_J2020_STATES)
        self._grid[0] = (p0, v0)
        self._min_idx = 0
        self._max_idx = 0

    def _extend_to(self, target_idx: int) -> None:
        sub_dt = self.step / self.n_substeps
        if target_idx > self._max_idx:
            p_cur, v_cur = self._grid[self._max_idx]
            pos = [list(x) for x in p_cur]
            vel = [list(x) for x in v_cur]
            for idx in range(self._max_idx + 1, target_idx + 1):
                for _ in range(self.n_substeps):
                    _rk4_solar_system_step(pos, vel, sub_dt)
                self._grid[idx] = (
                    tuple((x[0], x[1], x[2]) for x in pos),
                    tuple((x[0], x[1], x[2]) for x in vel),
                )
            self._max_idx = target_idx
        elif target_idx < self._min_idx:
            p_cur, v_cur = self._grid[self._min_idx]
            pos = [list(x) for x in p_cur]
            vel = [list(x) for x in v_cur]
            for idx in range(self._min_idx - 1, target_idx - 1, -1):
                for _ in range(self.n_substeps):
                    _rk4_solar_system_step(pos, vel, -sub_dt)
                self._grid[idx] = (
                    tuple((x[0], x[1], x[2]) for x in pos),
                    tuple((x[0], x[1], x[2]) for x in vel),
                )
            self._min_idx = target_idx

    def body_positions(self, t_tdb: float) -> list[tuple[float, float, float]]:
        """Return J2000 equatorial barycentric positions [AU] of all 10 bodies at ``t_tdb``."""
        u = (t_tdb - DE441_EPOCH_MJD_TDB) / self.step
        i0 = math.floor(u)
        i1 = i0 + 1
        if i0 < self._min_idx:
            self._extend_to(i0 - 16)
        if i1 > self._max_idx:
            self._extend_to(i1 + 16)
        s = u - i0
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = (s3 - 2.0 * s2 + s) * self.step
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = (s3 - s2) * self.step

        p0, v0 = self._grid[i0]
        p1, v1 = self._grid[i1]
        out: list[tuple[float, float, float]] = []
        for b in range(10):
            pb0, vb0 = p0[b], v0[b]
            pb1, vb1 = p1[b], v1[b]
            out.append(
                (
                    h00 * pb0[0] + h10 * vb0[0] + h01 * pb1[0] + h11 * vb1[0],
                    h00 * pb0[1] + h10 * vb0[1] + h01 * pb1[1] + h11 * vb1[1],
                    h00 * pb0[2] + h10 * vb0[2] + h01 * pb1[2] + h11 * vb1[2],
                )
            )
        return out

    def earth_bary_pos(self, t_tdb: float) -> tuple[float, float, float]:
        """Return J2000 equatorial barycentric position of Earth center [AU]."""
        emb = self.body_positions(t_tdb)[3]
        rm = _moon_geocentric_eq_au(t_tdb)
        return (
            emb[0] - F_EMB_TO_EARTH * rm[0],
            emb[1] - F_EMB_TO_EARTH * rm[1],
            emb[2] - F_EMB_TO_EARTH * rm[2],
        )


_DEFAULT_EPHEM: SolarSystemEphemeris | None = None


def get_ephemeris() -> SolarSystemEphemeris:
    """Return process-wide cached 10-body Solar System ephemeris."""
    global _DEFAULT_EPHEM
    if _DEFAULT_EPHEM is None:
        _DEFAULT_EPHEM = SolarSystemEphemeris(step_days=2.0)
    return _DEFAULT_EPHEM


def _era00(mjd_utc: float) -> float:
    """IAU 2000 Earth Rotation Angle [rad] (UT1 ~ UTC to < 0.9 s -> < 400 m)."""
    du = mjd_utc - 51544.5
    frac = (0.7790572732640 + 0.00273781191135448 * du + (du % 1.0)) % 1.0
    return 2.0 * math.pi * frac


def _gmst_rad(mjd_utc: float, t_tdb: float) -> float:
    """Greenwich Mean Sidereal Time [rad] from ERA00 + IAU 2006 precession polynomial."""
    T = (t_tdb - 51544.5) / 36525.0
    a2r = math.pi / (180.0 * 3600.0)
    poly = (
        0.014506
        + 4612.156534 * T
        + 1.3915817 * T * T
        - 0.00000044 * T * T * T
        - 0.000029956 * T * T * T * T
    )
    return _era00(mjd_utc) + poly * a2r


def _precess_of_date_to_j2000(v: tuple[float, float, float], t_tdb: float) -> tuple[float, float, float]:
    """Rotate vector from mean equator/equinox of date to J2000 via IAU 1976 Lieske precession (P^T)."""
    T = (t_tdb - 51544.5) / 36525.0
    a2r = math.pi / (180.0 * 3600.0)
    zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T * T * T) * a2r
    z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T * T * T) * a2r
    theta = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T * T * T) * a2r

    cz, sz = math.cos(z), math.sin(z)
    ct, st = math.cos(theta), math.sin(theta)
    cza, sza = math.cos(zeta), math.sin(zeta)

    # True inverse Lieske precession P^T = Rz(+zeta) * Ry(-theta) * Rz(+z)
    # Step 1: Rz(+z)
    x1 = cz * v[0] + sz * v[1]
    y1 = -sz * v[0] + cz * v[1]
    z1 = v[2]
    # Step 2: Ry(-theta)
    x2 = ct * x1 + st * z1
    y2 = y1
    z2 = -st * x1 + ct * z1
    # Step 3: Rz(+zeta)
    x3 = cza * x2 + sza * y2
    y3 = -sza * x2 + cza * y2
    z3 = z2
    return (x3, y3, z3)


def topocentric_bary_pos(
    mjd_utc: float,
    stn: str,
    *,
    ephem: SolarSystemEphemeris | None = None,
    obscodes: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[tuple[float, float, float], float]:
    """Compute topocentric ICRF barycentric observer position [AU] and TDB MJD."""
    ep = ephem or get_ephemeris()
    obs_map = obscodes or BUILTIN_OBSCODES
    t_tdb = utc_mjd_to_tdb_mjd(mjd_utc)
    ex, ey, ez = ep.earth_bary_pos(t_tdb)

    code = str(stn).strip()
    if code == "500" or code not in obs_map:
        return (ex, ey, ez), t_tdb

    lon_deg, rcos, rsin = obs_map[code]
    lam = _gmst_rad(mjd_utc, t_tdb) + math.radians(lon_deg)
    v_tod = (
        R_EARTH_AU * rcos * math.cos(lam),
        R_EARTH_AU * rcos * math.sin(lam),
        R_EARTH_AU * rsin,
    )
    vx, vy, vz = _precess_of_date_to_j2000(v_tod, t_tdb)
    return (ex + vx, ey + vy, ez + vz), t_tdb


# ---------------------------------------------------------------------------
# 10-Body Test-Particle Propagator & Light-Time Iteration
# ---------------------------------------------------------------------------


def _particle_accel(
    rx: float, ry: float, rz: float, t_tdb: float, ephem: SolarSystemEphemeris
) -> tuple[float, float, float]:
    bodies = ephem.body_positions(t_tdb)
    ax = ay = az = 0.0
    for b in range(10):
        bx, by, bz = bodies[b]
        dx = bx - rx
        dy = by - ry
        dz = bz - rz
        d2 = dx * dx + dy * dy + dz * dz
        fac = BODY_GMS[b] / (d2 * math.sqrt(d2))
        ax += fac * dx
        ay += fac * dy
        az += fac * dz
    return ax, ay, az


def _rk4_particle_step(
    st: list[float], t_tdb: float, dt: float, ephem: SolarSystemEphemeris
) -> list[float]:
    x, y, z, vx, vy, vz = st
    ax1, ay1, az1 = _particle_accel(x, y, z, t_tdb, ephem)

    h2 = 0.5 * dt
    t_mid = t_tdb + h2
    x2, y2, z2 = x + h2 * vx, y + h2 * vy, z + h2 * vz
    vx2, vy2, vz2 = vx + h2 * ax1, vy + h2 * ay1, vz + h2 * az1
    ax2, ay2, az2 = _particle_accel(x2, y2, z2, t_mid, ephem)

    x3, y3, z3 = x + h2 * vx2, y + h2 * vy2, z + h2 * vz2
    vx3, vy3, vz3 = vx + h2 * ax2, vy + h2 * ay2, vz + h2 * az2
    ax3, ay3, az3 = _particle_accel(x3, y3, z3, t_mid, ephem)

    t_end = t_tdb + dt
    x4, y4, z4 = x + dt * vx3, y + dt * vy3, z + dt * vz3
    vx4, vy4, vz4 = vx + dt * ax3, vy + dt * ay3, vz + dt * az3
    ax4, ay4, az4 = _particle_accel(x4, y4, z4, t_end, ephem)

    c6 = dt / 6.0
    return [
        x + c6 * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4),
        y + c6 * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4),
        z + c6 * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4),
        vx + c6 * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4),
        vy + c6 * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4),
        vz + c6 * (az1 + 2.0 * az2 + 2.0 * az3 + az4),
    ]


def integrate_10body_states(
    state0: Sequence[float],
    t0_tdb: float,
    t_eval_tdb: Sequence[float],
    *,
    ephem: SolarSystemEphemeris | None = None,
    max_step_days: float = 20.0,
) -> list[list[float]]:
    """Integrate a barycentric 6-vector ``[x,y,z,vx,vy,vz]`` to all ``t_eval_tdb`` epochs."""
    ep = ephem or get_ephemeris()
    r0 = math.sqrt(state0[0] ** 2 + state0[1] ** 2 + state0[2] ** 2)
    # Adaptive safe step cap: ~20 days for outer SS (r>=30 AU), finer for inner SS
    step_cap = min(max_step_days, max(0.5, 0.5 * r0))

    n = len(t_eval_tdb)
    results: list[list[float]] = [[0.0] * 6 for _ in range(n)]

    fwd = sorted([(t_eval_tdb[i], i) for i in range(n) if t_eval_tdb[i] >= t0_tdb])
    bwd = sorted([(t_eval_tdb[i], i) for i in range(n) if t_eval_tdb[i] < t0_tdb], reverse=True)

    for branch in (fwd, bwd):
        if not branch:
            continue
        st = [float(v) for v in state0]
        t_cur = float(t0_tdb)
        for t_target, idx in branch:
            span = t_target - t_cur
            if abs(span) > 1e-12:
                n_steps = max(1, int(math.ceil(abs(span) / step_cap)))
                dt = span / n_steps
                for _ in range(n_steps):
                    st = _rk4_particle_step(st, t_cur, dt, ep)
                    t_cur += dt
                t_cur = t_target
            results[idx] = st[:]
    return results


def predict_radec_10body(
    state0: Sequence[float],
    t0_tdb: float,
    mjd_utc_list: Sequence[float],
    stn_list: Sequence[str],
    *,
    ephem: SolarSystemEphemeris | None = None,
    obscodes: dict[str, tuple[float, float, float]] | None = None,
    obs_cache: list[tuple[tuple[float, float, float], float]] | None = None,
    n_lt_iter: int = 2,
) -> tuple[list[float], list[float], list[float], list[list[float]]]:
    """Predict topocentric astrometric ICRF ``(ra_deg, dec_deg, delta_au, r_bary)`` with light-time iteration."""
    ep = ephem or get_ephemeris()
    if obs_cache is None:
        obs_cache = [
            topocentric_bary_pos(m, s, ephem=ep, obscodes=obscodes)
            for m, s in zip(mjd_utc_list, stn_list)
        ]
    obs_pos = [x[0] for x in obs_cache]
    t_obs = [x[1] for x in obs_cache]

    st_obs = integrate_10body_states(state0, t0_tdb, t_obs, ephem=ep)
    tau = [
        math.sqrt(
            (st_obs[i][0] - obs_pos[i][0]) ** 2
            + (st_obs[i][1] - obs_pos[i][1]) ** 2
            + (st_obs[i][2] - obs_pos[i][2]) ** 2
        )
        / C_AUD
        for i in range(len(t_obs))
    ]

    st_em = st_obs
    rhos = [0.0] * len(t_obs)
    ras = [0.0] * len(t_obs)
    decs = [0.0] * len(t_obs)

    for _ in range(max(1, n_lt_iter)):
        t_em = [t_obs[i] - tau[i] for i in range(len(t_obs))]
        st_em = integrate_10body_states(state0, t0_tdb, t_em, ephem=ep)
        for i in range(len(t_obs)):
            dx = st_em[i][0] - obs_pos[i][0]
            dy = st_em[i][1] - obs_pos[i][1]
            dz = st_em[i][2] - obs_pos[i][2]
            rho = math.sqrt(dx * dx + dy * dy + dz * dz)
            rhos[i] = rho
            tau[i] = rho / C_AUD
            ras[i] = math.degrees(math.atan2(dy, dx)) % 360.0
            decs[i] = math.degrees(math.asin(max(-1.0, min(1.0, dz / rho))))

    return ras, decs, rhos, [s[:3] for s in st_em]


# ---------------------------------------------------------------------------
# Barycentric Keplerian Elements (STRICT MU_SSB)
# ---------------------------------------------------------------------------


def state_to_bary_kepler(state: Sequence[float]) -> dict[str, float]:
    """Convert barycentric J2000 equatorial ``[x,y,z,vx,vy,vz]`` to ecliptic Kepler elements using ``MU_SSB``."""
    rx, ry, rz = float(state[0]), float(state[1]), float(state[2])
    vx, vy, vz = float(state[3]), float(state[4]), float(state[5])
    # Equatorial -> Ecliptic J2000
    r = (rx, ry * COS_EPS + rz * SIN_EPS, -ry * SIN_EPS + rz * COS_EPS)
    v = (vx, vy * COS_EPS + vz * SIN_EPS, -vy * SIN_EPS + vz * COS_EPS)

    rmag = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    vmag2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    h = (
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    )
    hmag = math.sqrt(h[0] ** 2 + h[1] ** 2 + h[2] ** 2)
    inc = math.degrees(math.acos(max(-1.0, min(1.0, h[2] / hmag))))

    nx, ny = -h[1], h[0]
    nmag = math.hypot(nx, ny)

    vxh = (
        v[1] * h[2] - v[2] * h[1],
        v[2] * h[0] - v[0] * h[2],
        v[0] * h[1] - v[1] * h[0],
    )
    e_vec = (
        vxh[0] / MU_SSB - r[0] / rmag,
        vxh[1] / MU_SSB - r[1] / rmag,
        vxh[2] / MU_SSB - r[2] / rmag,
    )
    e = math.sqrt(e_vec[0] ** 2 + e_vec[1] ** 2 + e_vec[2] ** 2)
    energy = 0.5 * vmag2 - MU_SSB / rmag
    a = -MU_SSB / (2.0 * energy) if abs(energy) > 1e-15 else 1e9
    q = a * (1.0 - e)
    Q = a * (1.0 + e) if (e < 1.0 and a > 0.0) else 1e9

    node = math.degrees(math.atan2(ny, nx)) % 360.0 if nmag > 1e-12 else 0.0
    if nmag > 1e-12 and e > 1e-12:
        cos_w = max(-1.0, min(1.0, (nx * e_vec[0] + ny * e_vec[1]) / (nmag * e)))
        peri = math.degrees(math.acos(cos_w))
        if e_vec[2] < 0.0:
            peri = 360.0 - peri
    else:
        peri = 0.0

    if e > 1e-12 and e < 1.0:
        cos_nu = max(
            -1.0,
            min(1.0, (e_vec[0] * r[0] + e_vec[1] * r[1] + e_vec[2] * r[2]) / (e * rmag)),
        )
        nu = math.acos(cos_nu)
        if r[0] * v[0] + r[1] * v[1] + r[2] * v[2] < 0.0:
            nu = 2.0 * math.pi - nu
        E = 2.0 * math.atan2(
            math.sqrt(1.0 - e) * math.sin(0.5 * nu),
            math.sqrt(1.0 + e) * math.cos(0.5 * nu),
        )
        M = math.degrees(E - e * math.sin(E)) % 360.0
    else:
        M = 0.0

    n_deg_day = math.degrees(math.sqrt(MU_SSB / (abs(a) ** 3))) if a > 0.0 else 0.0
    period_yr = (360.0 / n_deg_day / 365.25) if n_deg_day > 0.0 else 0.0
    return {
        "a": a,
        "e": e,
        "q": q,
        "Q": Q,
        "i": inc,
        "node": node,
        "peri": peri,
        "M": M,
        "n_deg_per_day": n_deg_day,
        "period_yr": period_yr,
        "r_bary": rmag,
    }


def kepler_to_bary_state(
    a: float,
    e: float,
    inc_deg: float,
    node_deg: float,
    peri_deg: float,
    M_deg: float,
    epoch_mjd_tdb: float,
    t0_tdb: float,
) -> list[float]:
    """Convert barycentric J2000 ecliptic Keplerian elements (``MU_SSB``) to equatorial 6-state."""
    n = math.sqrt(MU_SSB / (abs(a) ** 3))
    M = math.radians(M_deg) + n * (t0_tdb - epoch_mjd_tdb)
    M = (M + math.pi) % (2.0 * math.pi) - math.pi
    E = M
    for _ in range(12):
        E -= (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    cosE, sinE = math.cos(E), math.sin(E)
    sq = math.sqrt(max(1.0 - e * e, 1e-12))
    xo = a * (cosE - e)
    yo = a * sq * sinE
    r = a * (1.0 - e * cosE)
    vxo = -math.sqrt(MU_SSB * a) * sinE / r
    vyo = math.sqrt(MU_SSB * a) * sq * cosE / r

    w, Om, inc = math.radians(peri_deg), math.radians(node_deg), math.radians(inc_deg)
    cw, sw = math.cos(w), math.sin(w)
    cO, sO = math.cos(Om), math.sin(Om)
    ci, si = math.cos(inc), math.sin(inc)

    Px, Py, Pz = cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si
    Qx, Qy, Qz = -cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si

    re = (Px * xo + Qx * yo, Py * xo + Qy * yo, Pz * xo + Qz * yo)
    ve = (Px * vxo + Qx * vyo, Py * vxo + Qy * vyo, Pz * vxo + Qz * vyo)
    return [
        re[0],
        re[1] * COS_EPS - re[2] * SIN_EPS,
        re[1] * SIN_EPS + re[2] * COS_EPS,
        ve[0],
        ve[1] * COS_EPS - ve[2] * SIN_EPS,
        ve[1] * SIN_EPS + ve[2] * COS_EPS,
    ]


# ---------------------------------------------------------------------------
# Pure-Stdlib Levenberg-Marquardt 6-State Orbit Fitter & Cold-Start LOOpO
# ---------------------------------------------------------------------------


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve small dense ``n x n`` linear system via Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-18:
            return None
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def _normalize_obs(obs_list: Sequence[dict[str, Any]], sigma_default: float = 0.15) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for o in obs_list:
        mjd = float(o["mjd"]) if "mjd" in o else parse_isot_utc_to_mjd(str(o["obsTime"]))
        sig = o.get("sig")
        if sig is None:
            r_ra = float(o.get("rmsRA") or 0.0)
            r_dec = float(o.get("rmsDec") or 0.0)
            sig = max(r_ra, r_dec, sigma_default)
        norm.append(
            {
                "mjd": mjd,
                "ra": float(o["ra"]),
                "dec": float(o["dec"]),
                "stn": str(o["stn"]).strip(),
                "sig": max(float(sig), 0.02),
                "opp": o.get("opp"),
                "obsTime": o.get("obsTime", ""),
            }
        )
    norm.sort(key=lambda x: x["mjd"])
    return norm


def _cold_start_guess(
    obs: list[dict[str, Any]],
    t0_tdb: float,
    obs_cache: list[tuple[tuple[float, float, float], float]],
    r_guess_au: float,
) -> list[float]:
    """Generate a cold-start barycentric 6-vector at ``t0_tdb`` along observed sightlines."""
    def _uvec(ra_d: float, dec_d: float) -> tuple[float, float, float]:
        r, d = math.radians(ra_d), math.radians(dec_d)
        cd = math.cos(d)
        return (cd * math.cos(r), cd * math.sin(r), math.sin(d))

    ia, ib = 0, len(obs) - 1
    dt_ab = max(obs[ib]["mjd"] - obs[ia]["mjd"], 1e-3)
    ea, eb = obs_cache[ia][0], obs_cache[ib][0]
    ua, ub = _uvec(obs[ia]["ra"], obs[ia]["dec"]), _uvec(obs[ib]["ra"], obs[ib]["dec"])
    pa = (ea[0] + r_guess_au * ua[0], ea[1] + r_guess_au * ua[1], ea[2] + r_guess_au * ua[2])
    pb = (eb[0] + r_guess_au * ub[0], eb[1] + r_guess_au * ub[1], eb[2] + r_guess_au * ub[2])
    v_chord = ((pb[0] - pa[0]) / dt_ab, (pb[1] - pa[1]) / dt_ab, (pb[2] - pa[2]) / dt_ab)

    im = len(obs) // 2
    em = obs_cache[im][0]
    um = _uvec(obs[im]["ra"], obs[im]["dec"])
    pm = (em[0] + r_guess_au * um[0], em[1] + r_guess_au * um[1], em[2] + r_guess_au * um[2])
    dt_m = t0_tdb - obs_cache[im][1]
    return [
        pm[0] + v_chord[0] * dt_m,
        pm[1] + v_chord[1] * dt_m,
        pm[2] + v_chord[2] * dt_m,
        v_chord[0],
        v_chord[1],
        v_chord[2],
    ]


@dataclass
class OrbitFitResult:
    """Result of pure-stdlib 10-body barycentric orbit fit."""

    success: bool
    n_obs: int
    arc_days: float
    arc_years: float
    t0_mjd_tdb: float
    state0: list[float]
    rms_1d_as: float
    rms_2d_as: float
    max_2d_as: float
    chi2: float
    dof: int
    chi2_dof: float
    elements_bary: dict[str, float]
    residuals: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "n_obs": self.n_obs,
            "arc_days": round(self.arc_days, 4),
            "arc_years": round(self.arc_years, 4),
            "t0_mjd_tdb": round(self.t0_mjd_tdb, 6),
            "state0": [round(x, 12) for x in self.state0],
            "rms_1d_as": round(self.rms_1d_as, 4),
            "rms_2d_as": round(self.rms_2d_as, 4),
            "max_2d_as": round(self.max_2d_as, 4),
            "chi2": round(self.chi2, 3),
            "dof": self.dof,
            "chi2_dof": round(self.chi2_dof, 3),
            "elements_bary": {k: round(v, 6) for k, v in self.elements_bary.items()},
        }


def _compute_residuals(
    st: Sequence[float],
    t0_tdb: float,
    obs: list[dict[str, Any]],
    obs_cache: list[tuple[tuple[float, float, float], float]],
    ephem: SolarSystemEphemeris,
    n_lt_iter: int = 2,
) -> tuple[list[float], list[float], list[float]]:
    mjds = [o["mjd"] for o in obs]
    stns = [o["stn"] for o in obs]
    pra, pdec, _, _ = predict_radec_10body(
        st, t0_tdb, mjds, stns, ephem=ephem, obs_cache=obs_cache, n_lt_iter=n_lt_iter
    )
    res_ra: list[float] = []
    res_dec: list[float] = []
    wres: list[float] = []
    for i, o in enumerate(obs):
        dra = ((o["ra"] - pra[i] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(o["dec"])) * 3600.0
        ddec = (o["dec"] - pdec[i]) * 3600.0
        res_ra.append(dra)
        res_dec.append(ddec)
        wres.append(dra / o["sig"])
        wres.append(ddec / o["sig"])
    return res_ra, res_dec, wres


def _lm_refine(
    init_state: list[float],
    t0_tdb: float,
    obs: list[dict[str, Any]],
    obs_cache: list[tuple[tuple[float, float, float], float]],
    ephem: SolarSystemEphemeris,
    max_iter: int = 30,
) -> tuple[list[float], float, list[float], list[float]]:
    scales = (1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3)
    eps = 1e-6
    x = [init_state[j] / scales[j] for j in range(6)]

    st = [x[j] * scales[j] for j in range(6)]
    res_ra, res_dec, r_vec = _compute_residuals(st, t0_tdb, obs, obs_cache, ephem)
    cost = sum(v * v for v in r_vec)
    lam = 1e-3

    for _ in range(max_iter):
        # Forward finite-difference Jacobian of weighted residuals w.r.t. scaled state
        m = len(r_vec)
        J_cols: list[list[float]] = []
        for j in range(6):
            st_p = st[:]
            step = eps * scales[j]
            st_p[j] += step
            _, _, r_p = _compute_residuals(st_p, t0_tdb, obs, obs_cache, ephem, n_lt_iter=1)
            J_cols.append([(r_p[k] - r_vec[k]) / eps for k in range(m)])

        # Normal equations (J^T J + lam * diag(J^T J)) dx = -J^T r
        jtj = [[0.0] * 6 for _ in range(6)]
        jtr = [0.0] * 6
        for i in range(6):
            ci = J_cols[i]
            jtr[i] = -sum(ci[k] * r_vec[k] for k in range(m))
            for j in range(i, 6):
                cj = J_cols[j]
                val = sum(ci[k] * cj[k] for k in range(m))
                jtj[i][j] = val
                jtj[j][i] = val

        accepted = False
        for _ in range(10):
            A = [row[:] for row in jtj]
            for i in range(6):
                A[i][i] += lam * max(jtj[i][i], 1e-6)
            dx = _solve_linear_system(A, jtr)
            if dx is None:
                lam *= 10.0
                continue
            x_try = [x[j] + dx[j] for j in range(6)]
            st_try = [x_try[j] * scales[j] for j in range(6)]
            r_try_mag = math.sqrt(st_try[0] ** 2 + st_try[1] ** 2 + st_try[2] ** 2)
            if r_try_mag < 0.05 or r_try_mag > 1e4:
                lam *= 10.0
                continue
            ra_t, dec_t, rv_t = _compute_residuals(st_try, t0_tdb, obs, obs_cache, ephem)
            cost_t = sum(v * v for v in rv_t)
            if cost_t < cost:
                rel_imp = (cost - cost_t) / max(cost, 1e-12)
                x, st, res_ra, res_dec, r_vec, cost = x_try, st_try, ra_t, dec_t, rv_t, cost_t
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if rel_imp < 1e-10 and max(abs(d) for d in dx) < 1e-9:
                    return st, cost, res_ra, res_dec
                break
            lam *= 5.0

        if not accepted:
            break
    return st, cost, res_ra, res_dec


def fit_orbit_10body(
    obs_list: Sequence[dict[str, Any]],
    *,
    init_state: Sequence[float] | None = None,
    t0_mjd_utc: float | None = None,
    sigma_default: float = 0.15,
    ephem: SolarSystemEphemeris | None = None,
    obscodes: dict[str, tuple[float, float, float]] | None = None,
    cold_start_radii_au: Sequence[float] = (42.0, 20.0, 75.0, 2.8),
) -> OrbitFitResult:
    """Fit a 10-body barycentric orbit to optical astrometry (cold-start by default)."""
    if len(obs_list) < 3:
        raise ValueError(f"Need at least 3 observations to fit a 6-parameter orbit (got {len(obs_list)}).")

    ep = ephem or get_ephemeris()
    obs = _normalize_obs(obs_list, sigma_default=sigma_default)
    obs_cache = [
        topocentric_bary_pos(o["mjd"], o["stn"], ephem=ep, obscodes=obscodes)
        for o in obs
    ]
    if t0_mjd_utc is None:
        t0_mjd_utc = obs[len(obs) // 2]["mjd"]
    t0_tdb = utc_mjd_to_tdb_mjd(float(t0_mjd_utc))

    if init_state is not None:
        best_st, best_cost, best_ra, best_dec = _lm_refine(
            [float(v) for v in init_state], t0_tdb, obs, obs_cache, ep
        )
    else:
        best_tuple: tuple[list[float], float, list[float], list[float]] | None = None
        for r_au in cold_start_radii_au:
            guess = _cold_start_guess(obs, t0_tdb, obs_cache, r_au)
            cand = _lm_refine(guess, t0_tdb, obs, obs_cache, ep, max_iter=25)
            if best_tuple is None or cand[1] < best_tuple[1]:
                best_tuple = cand
            # Early stop if chi2/dof is already well converged (< 3.0)
            dof_est = max(2 * len(obs) - 6, 1)
            if best_tuple[1] / dof_est < 3.0:
                break
        assert best_tuple is not None
        best_st, best_cost, best_ra, best_dec = best_tuple

    n = len(obs)
    dof = max(2 * n - 6, 1)
    res_2d = [math.hypot(x, y) for x, y in zip(best_ra, best_dec)]
    rms_1d = math.sqrt(sum(x * x + y * y for x, y in zip(best_ra, best_dec)) / (2.0 * n))
    rms_2d = math.sqrt(sum(t * t for t in res_2d) / n)
    max_2d = max(res_2d)
    arc_days = obs[-1]["mjd"] - obs[0]["mjd"]
    elems = state_to_bary_kepler(best_st)

    resid_rows = [
        {
            "mjd": round(obs[i]["mjd"], 6),
            "obsTime": obs[i]["obsTime"],
            "stn": obs[i]["stn"],
            "opp": obs[i]["opp"],
            "dra_as": round(best_ra[i], 4),
            "ddec_as": round(best_dec[i], 4),
            "tot_as": round(res_2d[i], 4),
            "sig_as": round(obs[i]["sig"], 4),
        }
        for i in range(n)
    ]

    return OrbitFitResult(
        success=math.isfinite(rms_1d) and rms_1d < 5.0,
        n_obs=n,
        arc_days=arc_days,
        arc_years=arc_days / 365.25,
        t0_mjd_tdb=t0_tdb,
        state0=best_st,
        rms_1d_as=rms_1d,
        rms_2d_as=rms_2d,
        max_2d_as=max_2d,
        chi2=best_cost,
        dof=dof,
        chi2_dof=best_cost / dof,
        elements_bary=elems,
        residuals=resid_rows,
    )


def _group_oppositions(obs: list[dict[str, Any]], gap_days: float = 120.0) -> dict[str, list[dict[str, Any]]]:
    """Group observations by explicit ``opp`` tag or automatic >120-day season gaps."""
    if all(o.get("opp") for o in obs):
        groups: dict[str, list[dict[str, Any]]] = {}
        for o in obs:
            groups.setdefault(str(o["opp"]), []).append(o)
        return groups

    groups = {}
    season_idx = 1
    prev_mjd: float | None = None
    for o in obs:
        if prev_mjd is not None and (o["mjd"] - prev_mjd) > gap_days:
            season_idx += 1
        key = f"opp_{season_idx}"
        groups.setdefault(key, []).append(o)
        prev_mjd = o["mjd"]
    return groups


def run_cold_start_loopo(
    obs_list: Sequence[dict[str, Any]],
    *,
    ephem: SolarSystemEphemeris | None = None,
    obscodes: dict[str, tuple[float, float, float]] | None = None,
    sigma_default: float = 0.15,
    gap_days: float = 120.0,
) -> list[dict[str, Any]]:
    """Run true cold-start Leave-One-Opposition-Out (LOOpO) blind holdout tests.

    For each opposition with at least 2 remaining oppositions and >= 4 remaining
    observations, fits a cold-start 10-body orbit (``init_state=None``) excluding
    the held-out opposition, then measures blind prediction misses on the held-out
    observations.
    """
    ep = ephem or get_ephemeris()
    obs = _normalize_obs(obs_list, sigma_default=sigma_default)
    groups = _group_oppositions(obs, gap_days=gap_days)
    if len(groups) < 3:
        return []

    holdouts: list[dict[str, Any]] = []
    for held_key, held_obs in groups.items():
        train_obs = [o for k, lst in groups.items() if k != held_key for o in lst]
        if len(train_obs) < 4:
            continue
        fit = fit_orbit_10body(
            train_obs,
            init_state=None,
            sigma_default=sigma_default,
            ephem=ep,
            obscodes=obscodes,
        )
        pra, pdec, _, _ = predict_radec_10body(
            fit.state0,
            fit.t0_mjd_tdb,
            [o["mjd"] for o in held_obs],
            [o["stn"] for o in held_obs],
            ephem=ep,
            obscodes=obscodes,
        )
        misses: list[float] = []
        for i, o in enumerate(held_obs):
            dra = ((o["ra"] - pra[i] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(o["dec"])) * 3600.0
            ddec = (o["dec"] - pdec[i]) * 3600.0
            misses.append(round(math.hypot(dra, ddec), 4))
        sorted_m = sorted(misses)
        mid = len(sorted_m) // 2
        med_miss = sorted_m[mid] if len(sorted_m) % 2 == 1 else 0.5 * (sorted_m[mid - 1] + sorted_m[mid])
        holdouts.append(
            {
                "held_opposition": held_key,
                "cold_start": True,
                "n_train": len(train_obs),
                "n_held": len(held_obs),
                "train_rms_1d_as": round(fit.rms_1d_as, 4),
                "blind_misses_as": misses,
                "med_blind_miss_as": round(med_miss, 4),
                "max_blind_miss_as": round(max(misses), 4),
            }
        )
    return holdouts


def verify_orbit_bundle(
    bundle_or_path: dict[str, Any] | str | Path,
    *,
    max_rms_1d_as: float = 0.50,
    max_chi2_dof: float = 5.0,
    max_loopo_miss_as: float = 5.0,
    run_loopo: bool = True,
) -> dict[str, Any]:
    """Run full Stage 2/3 verification on an observation bundle JSON or dict."""
    if isinstance(bundle_or_path, (str, Path)):
        bundle = json.loads(Path(bundle_or_path).read_text(encoding="utf-8"))
    else:
        bundle = bundle_or_path

    desig = str(bundle.get("designation", "UNKNOWN"))
    obs = bundle["observations"]
    fit = fit_orbit_10body(obs, init_state=None)
    loopo = run_cold_start_loopo(obs) if run_loopo else []

    checks = {
        "fit_converged": fit.success,
        "rms_1d_ok": fit.rms_1d_as <= max_rms_1d_as,
        "chi2_dof_ok": fit.chi2_dof <= max_chi2_dof,
        "loopo_ok": all(h["max_blind_miss_as"] <= max_loopo_miss_as for h in loopo),
    }
    passed = all(checks.values())
    return {
        "designation": desig,
        "passed": passed,
        "checks": checks,
        "fit": fit.to_dict(),
        "residuals": fit.residuals,
        "loopo_holdouts": loopo,
    }
