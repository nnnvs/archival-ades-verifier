"""Stage 1: MPC Path B Exposure, Coverage, WCS, Signal/PSF & Moving-Object Checks.

Implements the four Path B verification steps from the IAU Minor Planet Center
archival validation specification:
  - 1a. Exposure & Mid-Time: ``DATE-OBS + 0.5 * EXPTIME`` UTC mid-exposure
        verification (explicitly flagging start-of-exposure and ``caldat``
        ``-1 d`` day-boundary bugs).
  - 1b. Coverage & Local Gaia DR3 Quadratic WCS: Strict ``EXTNAME`` HDU
        matching (immune to multi-CCD HDU-index shifts such as missing DECam
        ``S30``) + proper-motion-propagated ``deg=2`` Gaia DR3 tangent-plane
        WCS with exact Hat-matrix Leave-One-Out (LOO) residual diagnostics.
  - 1c. Signal & PSF Quality: Optimal PSF-matched SNR (``SNR_opt``),
        empirical correlated-noise matched-filter SNR (``SNR_emp`` vs
        ``max_neg``), circular aperture SNR (``SNR_ap``), 2D Gaussian FWHM
        ratio, ellipticity, peak-flux fraction, saturation/bleed proximity,
        and CCD edge distance.
  - 1d. Moving-Object & Self-Coadd Ghost Check: Cross-band (``g/r/i/z``)
        static reference cutout check (e.g., Legacy Survey DR10 / off-epoch
        stacks) that rejects stationary stars/galaxies while accurately
        distinguishing same-band DR10 self-coadd ghosts from static sources.

Pure-metadata functions (mid-time checks, Gaia proper-motion propagation,
cross-band ghost classification) require only the Python standard library.
FITS/pixel/WCS array functions require the optional ``[fits]`` extra
(``numpy``, ``astropy``, ``scipy``).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .ades_lint import parse_isot_utc_to_mjd

GAIA_DR3_EPOCH_MJD: float = 57388.5  # J2016.0
RAD_TO_ARCSEC: float = 206264.80624709636
_MJD_EPOCH = dt.datetime(1858, 11, 17, 0, 0, 0, tzinfo=dt.timezone.utc)


def _require_fits_stack() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import numpy, scipy, and astropy for pixel-level Stage 1 checks."""
    try:
        import numpy as np
        from astropy.io import fits
        from astropy.wcs import WCS
        from scipy.ndimage import convolve
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError(
            "Stage 1 FITS/pixel verification requires optional dependencies. "
            "Install them with: pip install 'archival-ades-verifier[fits]'"
        ) from exc
    return np, fits, WCS, convolve, least_squares


# ---------------------------------------------------------------------------
# 1a. Exposure & Mid-Time Verification
# ---------------------------------------------------------------------------


def parse_header_date_obs_to_mjd(date_obs: str) -> float:
    """Parse FITS ``DATE-OBS`` ISO string (with or without trailing ``Z``) to MJD."""
    s = date_obs.strip()
    if s.endswith("Z"):
        return parse_isot_utc_to_mjd(s)
    if "T" not in s:
        s = s + "T00:00:00"
    return parse_isot_utc_to_mjd(s + "Z")


def compute_mid_exposure_mjd(date_obs: str, exptime_s: float) -> float:
    """Compute exact UTC mid-exposure MJD = ``DATE-OBS + 0.5 * EXPTIME``."""
    if exptime_s < 0.0:
        raise ValueError(f"EXPTIME must be non-negative (got {exptime_s}).")
    mjd_start = parse_header_date_obs_to_mjd(date_obs)
    return mjd_start + 0.5 * float(exptime_s) / 86400.0


def mjd_to_isot_z(mjd: float, decimals: int = 2) -> str:
    """Format UTC MJD as ISO-8601 UTC string with trailing ``Z``."""
    total_sec = (mjd - 40587.0) * 86400.0
    scale = 10 ** decimals
    rounded_ticks = int(round(total_sec * scale))
    whole_sec, frac_ticks = divmod(rounded_ticks, scale)
    stamp = dt.datetime.fromtimestamp(whole_sec, tz=dt.timezone.utc)
    if decimals == 0:
        return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{frac_ticks:0{decimals}d}Z"


@dataclass
class MidTimeCheckResult:
    """Result of Stage 1a mid-exposure UTC verification."""

    passed: bool
    diagnosis: str  # OK, START_OF_EXPOSURE_BUG, END_OF_EXPOSURE_BUG, CALDAT_DAY_OFFSET_BUG, TIME_MISMATCH
    reported_mjd: float
    expected_mid_mjd: float
    offset_s: float
    exptime_s: float
    message: str


def verify_mid_exposure_time(
    reported_obs_time: str,
    date_obs: str,
    exptime_s: float,
    *,
    tol_s: float = 1.0,
) -> MidTimeCheckResult:
    """Verify reported ADES ``obsTime`` equals ``DATE-OBS + 0.5 * EXPTIME`` UTC.

    Explicitly diagnoses the two most common archival timestamp bugs:
      - Reporting start-of-exposure (``DATE-OBS`` without ``+ EXPTIME/2``).
      - ``caldat`` observing-night ``-1 d`` (or ``+1 d``) day-boundary offsets.
    """
    mjd_rep = parse_isot_utc_to_mjd(reported_obs_time)
    mjd_start = parse_header_date_obs_to_mjd(date_obs)
    mjd_mid = mjd_start + 0.5 * float(exptime_s) / 86400.0
    offset_s = (mjd_rep - mjd_mid) * 86400.0

    if abs(offset_s) <= tol_s:
        return MidTimeCheckResult(
            passed=True,
            diagnosis="OK",
            reported_mjd=mjd_rep,
            expected_mid_mjd=mjd_mid,
            offset_s=offset_s,
            exptime_s=float(exptime_s),
            message=f"Mid-exposure UTC verified (offset={offset_s:+.3f}s <= {tol_s:.1f}s).",
        )

    # Check start-of-exposure mistake (reported ~ DATE-OBS)
    if exptime_s >= 2.0 * tol_s and abs((mjd_rep - mjd_start) * 86400.0) <= tol_s:
        return MidTimeCheckResult(
            passed=False,
            diagnosis="START_OF_EXPOSURE_BUG",
            reported_mjd=mjd_rep,
            expected_mid_mjd=mjd_mid,
            offset_s=offset_s,
            exptime_s=float(exptime_s),
            message=(
                f"Reported obsTime matches exposure START (DATE-OBS) instead of mid-exposure "
                f"(offset={offset_s:+.2f}s vs -EXPTIME/2={-0.5 * exptime_s:+.2f}s)."
            ),
        )

    # Check end-of-exposure mistake (reported ~ DATE-OBS + EXPTIME)
    mjd_end = mjd_start + float(exptime_s) / 86400.0
    if exptime_s >= 2.0 * tol_s and abs((mjd_rep - mjd_end) * 86400.0) <= tol_s:
        return MidTimeCheckResult(
            passed=False,
            diagnosis="END_OF_EXPOSURE_BUG",
            reported_mjd=mjd_rep,
            expected_mid_mjd=mjd_mid,
            offset_s=offset_s,
            exptime_s=float(exptime_s),
            message=(
                f"Reported obsTime matches exposure END instead of mid-exposure "
                f"(offset={offset_s:+.2f}s vs +EXPTIME/2={+0.5 * exptime_s:+.2f}s)."
            ),
        )

    # Check +/- 1 day caldat day-boundary offset (within +/- 0.5*exptime + 30s of +-86400s)
    if abs(abs(offset_s) - 86400.0) <= max(30.0, 0.5 * float(exptime_s) + tol_s):
        return MidTimeCheckResult(
            passed=False,
            diagnosis="CALDAT_DAY_OFFSET_BUG",
            reported_mjd=mjd_rep,
            expected_mid_mjd=mjd_mid,
            offset_s=offset_s,
            exptime_s=float(exptime_s),
            message=(
                f"Reported obsTime is offset by {offset_s / 86400.0:+.4f} days "
                f"({offset_s:+.1f}s), consistent with a caldat day-boundary bug."
            ),
        )

    return MidTimeCheckResult(
        passed=False,
        diagnosis="TIME_MISMATCH",
        reported_mjd=mjd_rep,
        expected_mid_mjd=mjd_mid,
        offset_s=offset_s,
        exptime_s=float(exptime_s),
        message=(
            f"Reported obsTime differs from DATE-OBS + EXPTIME/2 by {offset_s:+.2f}s "
            f"(tolerance {tol_s:.1f}s)."
        ),
    )


# ---------------------------------------------------------------------------
# 1b. Coverage (Strict EXTNAME HDU Match) & Local Gaia DR3 Quadratic WCS
# ---------------------------------------------------------------------------


@dataclass
class MatchedCCDHDU:
    """Matched FITS CCD HDU and footprint metadata."""

    hdu_index: int
    extname: str
    x0: float
    y0: float
    nx: int
    ny: int
    edge_dist_px: float
    date_obs: str | None
    exptime_s: float
    mjd_mid: float | None
    filter_name: str
    data: Any
    header: Any
    wcs: Any


def match_ccd_hdu_by_extname(
    fits_source: str | Path | Any,
    ra_deg: float,
    dec_deg: float,
    *,
    expected_extname: str | None = None,
    edge_margin_px: float = 15.0,
) -> MatchedCCDHDU | None:
    """Locate the CCD HDU covering ``(ra_deg, dec_deg)`` using strict ``EXTNAME`` matching.

    Never relies on fragile integer HDU positions (which shift by +/-1 on DECam
    exposures missing CCD ``S30``). If ``expected_extname`` is provided, only an
    HDU whose ``EXTNAME`` matches ``expected_extname`` is accepted; otherwise all
    image HDUs are scanned by WCS containment and the best-interior CCD is chosen.

    Returns ``None`` if no matching CCD contains the target inside the active
    pixel footprint (e.g., inter-CCD chip gap or off-field pointing).
    """
    np, fits, WCS, _, _ = _require_fits_stack()

    close_after = False
    if isinstance(fits_source, (str, Path)):
        hdul = fits.open(fits_source)
        close_after = True
    else:
        hdul = fits_source

    try:
        phdr = hdul[0].header
        candidates: list[tuple[int, Any]] = [
            (i, h) for i, h in enumerate(hdul) if getattr(h, "data", None) is not None and h.data.ndim == 2
        ]
        if expected_extname is not None:
            want = expected_extname.strip().upper()
            candidates = [
                (i, h)
                for i, h in candidates
                if str(h.header.get("EXTNAME", "")).strip().upper() == want
            ]

        best: MatchedCCDHDU | None = None
        for idx, h in candidates:
            try:
                wcs = WCS(h.header)
                ny, nx = h.data.shape
                x_arr, y_arr = wcs.all_world2pix(float(ra_deg), float(dec_deg), 0)
                x0, y0 = float(x_arr), float(y_arr)
            except Exception:
                continue
            if not (math.isfinite(x0) and math.isfinite(y0)):
                continue
            edge_dist = min(x0, (nx - 1) - x0, y0, (ny - 1) - y0)
            if edge_dist < edge_margin_px:
                continue

            date_obs = h.header.get("DATE-OBS") or phdr.get("DATE-OBS")
            exptime_s = float(h.header.get("EXPTIME") or phdr.get("EXPTIME") or 0.0)
            mjd_mid = (
                compute_mid_exposure_mjd(str(date_obs), exptime_s) if date_obs else None
            )
            filt = str(h.header.get("FILTER") or phdr.get("FILTER") or "").strip()
            extname = str(h.header.get("EXTNAME", f"HDU{idx}")).strip()

            cand_obj = MatchedCCDHDU(
                hdu_index=idx,
                extname=extname,
                x0=x0,
                y0=y0,
                nx=int(nx),
                ny=int(ny),
                edge_dist_px=float(edge_dist),
                date_obs=str(date_obs) if date_obs is not None else None,
                exptime_s=exptime_s,
                mjd_mid=mjd_mid,
                filter_name=filt,
                data=np.array(h.data, dtype=np.float64, copy=True),
                header=h.header.copy(),
                wcs=wcs,
            )
            if best is None or cand_obj.edge_dist_px > best.edge_dist_px:
                best = cand_obj
        return best
    finally:
        if close_after:
            hdul.close()


def gnomonic_project(ra_deg: float, dec_deg: float, ra0_deg: float, dec0_deg: float) -> tuple[float, float]:
    """Gnomonic tangent-plane projection returning ``(xi, eta)`` in arcseconds."""
    r, d = math.radians(ra_deg), math.radians(dec_deg)
    r0, d0 = math.radians(ra0_deg), math.radians(dec0_deg)
    cd, sd = math.cos(d), math.sin(d)
    cd0, sd0 = math.cos(d0), math.sin(d0)
    dr = r - r0
    denom = sd0 * sd + cd0 * cd * math.cos(dr)
    xi = (cd * math.sin(dr) / denom) * RAD_TO_ARCSEC
    eta = ((cd0 * sd - sd0 * cd * math.cos(dr)) / denom) * RAD_TO_ARCSEC
    return xi, eta


def gnomonic_deproject(xi_as: float, eta_as: float, ra0_deg: float, dec0_deg: float) -> tuple[float, float]:
    """Inverse gnomonic projection from tangent-plane ``(xi, eta)`` [arcsec] to ICRS ``(ra, dec)``."""
    xi = xi_as / RAD_TO_ARCSEC
    eta = eta_as / RAD_TO_ARCSEC
    r0, d0 = math.radians(ra0_deg), math.radians(dec0_deg)
    rho = math.hypot(xi, eta)
    if rho < 1e-13:
        return ra0_deg % 360.0, dec0_deg
    c = math.atan(rho)
    sc, cc = math.sin(c), math.cos(c)
    dec = math.asin(max(-1.0, min(1.0, cc * math.sin(d0) + eta * sc * math.cos(d0) / rho)))
    ra = r0 + math.atan2(xi * sc, rho * math.cos(d0) * cc - eta * math.sin(d0) * sc)
    return math.degrees(ra) % 360.0, math.degrees(dec)


def propagate_gaia_dr3_stars(
    stars: Sequence[dict[str, float]],
    mjd_epoch: float,
    *,
    ref_mjd: float = GAIA_DR3_EPOCH_MJD,
) -> list[dict[str, float]]:
    """Propagate Gaia DR3 ``(ra, dec, pmra, pmdec)`` from ``J2016.0`` to exposure epoch.

    ``pmra`` is expected in mas/yr including ``cos(dec)`` (standard Gaia ``pmra``),
    and ``pmdec`` in mas/yr.
    """
    dt_yr = (float(mjd_epoch) - float(ref_mjd)) / 365.25
    out: list[dict[str, float]] = []
    for s in stars:
        ra = float(s["ra"])
        dec = float(s["dec"])
        pmra = float(s.get("pmra", 0.0) or 0.0)
        pmdec = float(s.get("pmdec", 0.0) or 0.0)
        cosd = max(0.1, math.cos(math.radians(dec)))
        ra_ep = (ra + (pmra / (3.6e6 * cosd)) * dt_yr) % 360.0
        dec_ep = dec + (pmdec / 3.6e6) * dt_yr
        rec = dict(s)
        rec["ra_epoch"] = ra_ep
        rec["dec_epoch"] = dec_ep
        out.append(rec)
    return out


@dataclass
class WCSFitResult:
    """Local Gaia DR3 polynomial WCS solution with Hat-matrix LOO diagnostics."""

    deg: int
    n_input: int
    n_kept: int
    loo_1d_as: float
    max_loo_2d_as: float
    fit_1d_as: float
    linear_loo_1d_as: float | None
    ra_center: float
    dec_center: float
    nx: int
    ny: int
    c_xi: list[float]
    c_eta: list[float]
    pix_to_icrs: Callable[[float, float], tuple[float, float]] = field(repr=False)


def fit_local_quadratic_wcs(
    matched_stars: Sequence[dict[str, float]],
    nx: int,
    ny: int,
    ra_center: float,
    dec_center: float,
    *,
    deg: int = 2,
    sigma_clip: float = 3.0,
    n_iter: int = 4,
) -> WCSFitResult:
    """Fit a local Gaia DR3 quadratic (or linear) tangent-plane WCS with Hat-matrix LOO CV.

    Each item in ``matched_stars`` must provide ``x``, ``y``, and epoch-propagated
    ``ra_epoch``/``dec_epoch`` (or ``ra``/``dec``). Also computes the ``deg=1``
    linear-WCS LOO residual for comparison to expose corner distortion (e.g.
    ``~0.35"`` MegaCam/DECam distortion that a linear WCS fails to model).
    """
    np, _, _, _, _ = _require_fits_stack()
    if deg not in (1, 2):
        raise ValueError(f"Only deg=1 or deg=2 supported (got {deg}).")
    min_stars = 10 if deg == 2 else 5
    if len(matched_stars) < min_stars:
        raise ValueError(
            f"Need at least {min_stars} matched stars for deg={deg} WCS (got {len(matched_stars)})."
        )

    xs = np.array([(float(s["x"]) - nx / 2.0) / (nx / 2.0) for s in matched_stars], dtype=np.float64)
    ys = np.array([(float(s["y"]) - ny / 2.0) / (ny / 2.0) for s in matched_stars], dtype=np.float64)
    xis = np.empty(len(matched_stars), dtype=np.float64)
    etas = np.empty(len(matched_stars), dtype=np.float64)
    for i, s in enumerate(matched_stars):
        ra_i = float(s.get("ra_epoch", s["ra"]))
        dec_i = float(s.get("dec_epoch", s["dec"]))
        xis[i], etas[i] = gnomonic_project(ra_i, dec_i, ra_center, dec_center)

    def _design(d: int) -> Any:
        if d == 2:
            return np.column_stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys])
        return np.column_stack([np.ones_like(xs), xs, ys])

    def _solve_loo(A_mat: Any, keep_mask: Any) -> tuple[Any, Any, float, float, float]:
        Ak = A_mat[keep_mask]
        c_x, _, _, _ = np.linalg.lstsq(Ak, xis[keep_mask], rcond=None)
        c_e, _, _, _ = np.linalg.lstsq(Ak, etas[keep_mask], rcond=None)
        res_x = xis[keep_mask] - Ak @ c_x
        res_e = etas[keep_mask] - Ak @ c_e
        fit_1d = float(np.sqrt(np.mean(np.concatenate([res_x, res_e]) ** 2)))
        H = Ak @ np.linalg.pinv(Ak)
        h_diag = np.clip(np.diag(H), 0.0, 0.99)
        loo_x = res_x / (1.0 - h_diag)
        loo_e = res_e / (1.0 - h_diag)
        loo_1d = float(np.sqrt(np.mean(np.concatenate([loo_x, loo_e]) ** 2)))
        max_loo_2d = float(np.max(np.hypot(loo_x, loo_e)))
        return c_x, c_e, loo_1d, max_loo_2d, fit_1d

    A_full = _design(deg)
    keep = np.ones(len(matched_stars), dtype=bool)
    for _ in range(n_iter):
        c_xi, _, _, _ = np.linalg.lstsq(A_full[keep], xis[keep], rcond=None)
        c_et, _, _, _ = np.linalg.lstsq(A_full[keep], etas[keep], rcond=None)
        r_2d = np.hypot(xis - A_full @ c_xi, etas - A_full @ c_et)
        sig = max(float(np.median(r_2d[keep])) * 1.4826, 0.015)
        new_keep = r_2d <= sigma_clip * sig
        if int(np.sum(new_keep)) < min_stars:
            break
        keep = new_keep

    c_xi, c_et, loo_1d, max_loo_2d, fit_1d = _solve_loo(A_full, keep)
    linear_loo: float | None = None
    if deg == 2:
        _, _, linear_loo, _, _ = _solve_loo(_design(1), keep)

    c_xi_list = [float(v) for v in c_xi]
    c_et_list = [float(v) for v in c_et]

    def pix_to_icrs(x: float, y: float) -> tuple[float, float]:
        xn = (x - nx / 2.0) / (nx / 2.0)
        yn = (y - ny / 2.0) / (ny / 2.0)
        if deg == 2:
            basis = (1.0, xn, yn, xn * xn, xn * yn, yn * yn)
        else:
            basis = (1.0, xn, yn)
        xi_v = sum(a * b for a, b in zip(c_xi_list, basis))
        et_v = sum(a * b for a, b in zip(c_et_list, basis))
        return gnomonic_deproject(xi_v, et_v, ra_center, dec_center)

    return WCSFitResult(
        deg=deg,
        n_input=len(matched_stars),
        n_kept=int(np.sum(keep)),
        loo_1d_as=loo_1d,
        max_loo_2d_as=max_loo_2d,
        fit_1d_as=fit_1d,
        linear_loo_1d_as=linear_loo,
        ra_center=float(ra_center),
        dec_center=float(dec_center),
        nx=int(nx),
        ny=int(ny),
        c_xi=c_xi_list,
        c_eta=c_et_list,
        pix_to_icrs=pix_to_icrs,
    )


# ---------------------------------------------------------------------------
# 1c. Signal & PSF Quality Metrics (Cosmic-Ray, Edge, Bleed-Trail Gates)
# ---------------------------------------------------------------------------


@dataclass
class PSFQualityResult:
    """Stage 1c PSF, SNR, and artifact-rejection metrics."""

    passed: bool
    flags: list[str]
    x_fit: float
    y_fit: float
    snr_opt: float
    snr_emp: float
    max_neg: float
    snr_ap: float
    fwhm_px: float
    fwhm_ratio: float
    ellip: float
    pk_frac: float
    pkfrac_ratio: float | None
    edge_dist_px: float
    near_saturation: bool


def measure_source_psf_and_snr(
    image: Any,
    x_c: float,
    y_c: float,
    star_fwhm_px: float,
    *,
    star_pkfrac: float | None = None,
    ap_rad: float = 4.0,
    patch_half: int = 14,
    mf_box_half: int = 40,
    edge_margin_px: float = 15.0,
    min_snr_opt: float = 4.5,
    min_snr_emp: float = 4.0,
    min_fwhm_ratio: float = 0.70,
    max_pkfrac_ratio: float = 2.0,
    max_ellip: float = 0.45,
    sat_threshold: float = 38000.0,
) -> PSFQualityResult:
    """Measure optimal/empirical/aperture SNR, 2D Gaussian PSF shape, and artifact flags."""
    np, _, _, convolve, least_squares = _require_fits_stack()
    data = np.asarray(image, dtype=np.float64)
    ny, nx = data.shape
    edge_dist = float(min(x_c, (nx - 1) - x_c, y_c, (ny - 1) - y_c))

    flags: list[str] = []
    if edge_dist < edge_margin_px:
        flags.append("EDGE_ARTIFACT")

    ix, iy = int(round(x_c)), int(round(y_c))
    # Matched-filter optimal + empirical correlated-noise SNR
    y0, y1 = max(0, iy - mf_box_half), min(ny, iy + mf_box_half + 1)
    x0, x1 = max(0, ix - mf_box_half), min(nx, ix + mf_box_half + 1)
    box = data[y0:y1, x0:x1]
    fin = box[np.isfinite(box)]
    if len(fin) < 64:
        return PSFQualityResult(
            passed=False,
            flags=flags + ["INSUFFICIENT_PIXELS"],
            x_fit=float(x_c),
            y_fit=float(y_c),
            snr_opt=0.0,
            snr_emp=0.0,
            max_neg=0.0,
            snr_ap=0.0,
            fwhm_px=0.0,
            fwhm_ratio=0.0,
            ellip=1.0,
            pk_frac=1.0,
            pkfrac_ratio=None,
            edge_dist_px=edge_dist,
            near_saturation=False,
        )

    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med))) * 1.4826
    sub_clean = np.nan_to_num(box - med, nan=0.0)

    sig_psf = max(float(star_fwhm_px) / 2.35482, 0.85)
    kr = int(math.ceil(3.0 * sig_psf))
    ky, kx = np.mgrid[-kr : kr + 1, -kr : kr + 1]
    ker = np.exp(-0.5 * (kx * kx + ky * ky) / (sig_psf * sig_psf))
    ker /= float(np.sum(ker))
    mf = convolve(sub_clean, ker, mode="nearest")

    lx, ly = ix - x0, iy - y0
    val_c = float(np.max(mf[max(0, ly - 1) : ly + 2, max(0, lx - 1) : lx + 2]))
    snr_opt = val_c / (max(mad, 1e-9) * math.sqrt(float(np.sum(ker * ker))))

    my, mx = np.mgrid[0 : mf.shape[0], 0 : mf.shape[1]]
    mrr = np.hypot(mx - lx, my - ly)
    bg_mask = (mrr >= max(6.0, 2.0 * star_fwhm_px)) & (mrr <= max(10.0, mf_box_half - kr))
    bg = mf[bg_mask]
    if len(bg) >= 20:
        bg_med = float(np.median(bg))
        bg_mad = float(np.median(np.abs(bg - bg_med))) * 1.4826
        snr_emp = (val_c - bg_med) / max(bg_mad, 1e-9)
        max_neg = float(-np.min(bg - bg_med) / max(bg_mad, 1e-9))
    else:
        snr_emp = snr_opt
        max_neg = 0.0

    # Local patch 2D elliptical Gaussian fit & aperture photometry
    py0, py1 = max(0, iy - patch_half), min(ny, iy + patch_half + 1)
    px0, px1 = max(0, ix - patch_half), min(nx, ix + patch_half + 1)
    patch = data[py0:py1, px0:px1]
    pny, pnx = patch.shape
    cx, cy = ix - px0, iy - py0
    yy, xx = np.mgrid[0:pny, 0:pnx]
    rr = np.hypot(xx - cx, yy - cy)

    # Check saturated pixels / bleed trails within 12 px
    near_sat = bool(np.any(patch[rr <= 12.0] >= sat_threshold))
    if near_sat:
        flags.append("BLEED_OR_SATURATION")

    ann = (rr >= min(8.0, max(5.0, patch_half - 4.0))) & (rr <= patch_half)
    ann_vals = patch[ann]
    ann_vals = ann_vals[np.isfinite(ann_vals)]
    if len(ann_vals) >= 10:
        p_med = float(np.median(ann_vals))
        p_mad = float(np.median(np.abs(ann_vals - p_med))) * 1.4826
        good = ann_vals[np.abs(ann_vals - p_med) < 3.0 * max(p_mad, 1e-6)]
        sky = float(np.median(good)) if len(good) >= 5 else p_med
        sky_std = float(np.std(good)) if len(good) >= 5 else max(p_mad, 1e-6)
    else:
        sky, sky_std, good = med, max(mad, 1e-6), fin

    sub = patch - sky
    inner = rr <= 3.5
    amp_init = float(np.nanmax(sub[inner])) if np.any(inner) else 0.0
    if amp_init <= 0.0 or not math.isfinite(amp_init):
        flags.append("NO_POSITIVE_FLUX")
        return PSFQualityResult(
            passed=False,
            flags=flags,
            x_fit=float(x_c),
            y_fit=float(y_c),
            snr_opt=round(snr_opt, 2),
            snr_emp=round(snr_emp, 2),
            max_neg=round(max_neg, 2),
            snr_ap=0.0,
            fwhm_px=0.0,
            fwhm_ratio=0.0,
            ellip=1.0,
            pk_frac=0.0,
            pkfrac_ratio=None,
            edge_dist_px=edge_dist,
            near_saturation=near_sat,
        )

    w = np.clip(np.nan_to_num(sub, nan=0.0) * inner, 0.0, None)
    wsum = float(np.sum(w))
    x_init = float(np.sum(xx * w) / wsum) if wsum > 0 else float(cx)
    y_init = float(np.sum(yy * w) / wsum) if wsum > 0 else float(cy)

    fit_mask = (np.hypot(xx - x_init, yy - y_init) <= 5.5) & np.isfinite(sub)
    xf, yf, zf = xx[fit_mask], yy[fit_mask], sub[fit_mask]
    p0 = [amp_init, x_init, y_init, sig_psf, sig_psf, 0.0]
    lb = [0.0, max(0.0, cx - 4.0), max(0.0, cy - 4.0), 0.25, 0.25, -math.pi]
    ub = [amp_init * 3.0 + 100.0, min(pnx - 1.0, cx + 4.0), min(pny - 1.0, cy + 4.0), 8.0, 8.0, math.pi]

    def _res(p: Any) -> Any:
        amp, gx, gy, sx, sy, th = p
        ct, st = math.cos(th), math.sin(th)
        dx, dy = xf - gx, yf - gy
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        return amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)) - zf

    sol = least_squares(_res, p0, bounds=(lb, ub), max_nfev=150)
    _, gx, gy, sx, sy, _ = [float(v) for v in sol.x]

    fwhm_px = 2.35482 * math.sqrt(sx * sy)
    fwhm_ratio = fwhm_px / max(float(star_fwhm_px), 1e-6)
    ellip = 1.0 - min(sx, sy) / max(sx, sy)

    r_c = np.hypot(xx - gx, yy - gy)
    ap_mask = (r_c <= ap_rad) & np.isfinite(sub)
    n_ap = int(np.sum(ap_mask))
    flux_ap = float(np.sum(sub[ap_mask])) if n_ap > 0 else 0.0
    pk_val = float(np.max(sub[r_c <= 2.5])) if np.any(r_c <= 2.5) else 0.0
    pk_frac = (pk_val / flux_ap) if flux_ap > 0 else 1.0
    snr_ap = (
        flux_ap / (sky_std * math.sqrt(n_ap * (1.0 + n_ap / max(len(good), 1))))
        if (flux_ap > 0 and sky_std > 0 and n_ap > 0)
        else 0.0
    )

    pkfrac_ratio: float | None = None
    if star_pkfrac is not None and star_pkfrac > 0:
        pkfrac_ratio = pk_frac / float(star_pkfrac)

    if snr_opt < min_snr_opt:
        flags.append("LOW_SNR_OPT")
    if snr_emp < min_snr_emp:
        flags.append("LOW_SNR_EMP")
    if max_neg > 0.0 and snr_emp <= max_neg:
        flags.append("CORRELATED_NOISE_TROUGH")
    if fwhm_ratio < min_fwhm_ratio:
        flags.append("COSMIC_RAY_NARROW_FWHM")
    if pkfrac_ratio is not None and pkfrac_ratio > max_pkfrac_ratio:
        flags.append("COSMIC_RAY_SHARP_PEAK")
    if ellip > max_ellip:
        flags.append("ELONGATED_OR_TRAIL")

    return PSFQualityResult(
        passed=len(flags) == 0,
        flags=flags,
        x_fit=float(px0 + gx),
        y_fit=float(py0 + gy),
        snr_opt=round(snr_opt, 2),
        snr_emp=round(snr_emp, 2),
        max_neg=round(max_neg, 2),
        snr_ap=round(snr_ap, 2),
        fwhm_px=round(fwhm_px, 3),
        fwhm_ratio=round(fwhm_ratio, 3),
        ellip=round(ellip, 3),
        pk_frac=round(pk_frac, 4),
        pkfrac_ratio=round(pkfrac_ratio, 3) if pkfrac_ratio is not None else None,
        edge_dist_px=round(edge_dist, 2),
        near_saturation=near_sat,
    )


# ---------------------------------------------------------------------------
# 1d. Moving-Object & Cross-Band Self-Coadd Ghost Verification
# ---------------------------------------------------------------------------


def measure_cutout_aperture_snr(
    cutout: Any,
    *,
    ap_rad: float = 3.5,
    ann_in: float = 10.0,
    ann_out: float = 22.0,
) -> float:
    """Measure centered circular-aperture SNR on a static reference cutout."""
    np, _, _, _, _ = _require_fits_stack()
    arr = np.asarray(cutout, dtype=np.float64)
    ny, nx = arr.shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy)
    ann = (rr >= ann_in) & (rr <= min(ann_out, min(cx, cy))) & np.isfinite(arr)
    vals = arr[ann]
    if len(vals) < 12:
        raise ValueError("Reference cutout has too few finite sky-annulus pixels.")
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    good = vals[np.abs(vals - med) < 3.0 * max(mad, 1e-9)]
    sky = float(np.median(good)) if len(good) >= 10 else med
    sig = float(np.median(np.abs(good - sky))) * 1.4826 if len(good) >= 10 else max(mad, 1e-9)
    ap = (rr <= ap_rad) & np.isfinite(arr)
    n_ap = int(np.sum(ap))
    if n_ap == 0:
        return 0.0
    flux = float(np.sum(arr[ap] - sky))
    return round(flux / (max(sig, 1e-9) * math.sqrt(n_ap)), 2)


@dataclass
class MovingCheckResult:
    """Stage 1d off-epoch / cross-band static-sky rejection result."""

    covered: bool
    is_moving: bool | None  # True=moving/blank, False=static source, None=undecided
    verdict: str  # ALL_BLANK, SELF_COADD_GHOST, STATIC_SOURCE, UNDECIDED_NO_REFERENCE, UNDECIDED_SAME_BAND_ONLY
    self_coadd_ghost: bool
    sci_band: str | None
    band_snrs: dict[str, float]
    recommended_ref_band: str | None


def classify_moving_vs_static(
    ref_band_snrs: dict[str, float] | None = None,
    *,
    sci_band: str | None = None,
    snr_threshold: float = 3.2,
    ref_cutouts: dict[str, Any] | None = None,
) -> MovingCheckResult:
    """Classify a candidate as moving vs stationary using multi-band reference cutouts.

    Handles the Legacy Survey DR10 / coadd self-contamination pitfall:
    when a single archival DECam exposure in ``sci_band`` (e.g., ``r``) was
    itself stacked into the DR10 coadd, the moving object can leave a faint
    same-band ghost (``SNR_r >= 3.2``) while all other bands (``g, i, z``)
    taken at different epochs are blank (``SNR < 3.2``).

    - ``ALL_BLANK``: Every available reference band has ``SNR < snr_threshold``
      -> ``is_moving = True``.
    - ``SELF_COADD_GHOST``: Only ``sci_band`` shows ``SNR >= snr_threshold`` and
      at least one other cross-band is covered with ``max(cross_snrs) < snr_threshold``
      -> ``is_moving = True``, ``self_coadd_ghost = True``.
    - ``STATIC_SOURCE``: Any cross-band (or any band when ``sci_band`` is unknown)
      shows ``SNR >= snr_threshold`` -> ``is_moving = False`` (stationary star/galaxy).
    - ``UNDECIDED_SAME_BAND_ONLY``: Only ``sci_band`` is available and it has
      ``SNR >= snr_threshold`` (cannot distinguish ghost from static source).
    - ``UNDECIDED_NO_REFERENCE``: No off-epoch reference bands cover the position.
    """
    snrs: dict[str, float] = {}
    if ref_band_snrs is not None:
        snrs.update({str(k): float(v) for k, v in ref_band_snrs.items()})
    if ref_cutouts is not None:
        for b, arr in ref_cutouts.items():
            if str(b) not in snrs and arr is not None:
                snrs[str(b)] = measure_cutout_aperture_snr(arr)

    if not snrs:
        return MovingCheckResult(
            covered=False,
            is_moving=None,
            verdict="UNDECIDED_NO_REFERENCE",
            self_coadd_ghost=False,
            sci_band=sci_band,
            band_snrs={},
            recommended_ref_band=None,
        )

    same_snr = snrs.get(sci_band) if (sci_band and sci_band in snrs) else None
    cross_bands = [b for b in snrs if b != sci_band]
    cross_snrs = [snrs[b] for b in cross_bands]

    all_blank = max(snrs.values()) < snr_threshold
    if all_blank:
        ref_band = next((b for b in ("r", "i", "g", "z") if b in snrs), next(iter(snrs)))
        return MovingCheckResult(
            covered=True,
            is_moving=True,
            verdict="ALL_BLANK",
            self_coadd_ghost=False,
            sci_band=sci_band,
            band_snrs=snrs,
            recommended_ref_band=ref_band,
        )

    if same_snr is not None and same_snr >= snr_threshold:
        if not cross_bands:
            return MovingCheckResult(
                covered=True,
                is_moving=None,
                verdict="UNDECIDED_SAME_BAND_ONLY",
                self_coadd_ghost=False,
                sci_band=sci_band,
                band_snrs=snrs,
                recommended_ref_band=sci_band,
            )
        if max(cross_snrs) < snr_threshold:
            ref_band = next((b for b in ("r", "i", "g", "z") if b in cross_bands), cross_bands[0])
            return MovingCheckResult(
                covered=True,
                is_moving=True,
                verdict="SELF_COADD_GHOST",
                self_coadd_ghost=True,
                sci_band=sci_band,
                band_snrs=snrs,
                recommended_ref_band=ref_band,
            )

    ref_band = next((b for b in cross_bands if snrs[b] >= snr_threshold), next(iter(snrs)))
    return MovingCheckResult(
        covered=True,
        is_moving=False,
        verdict="STATIC_SOURCE",
        self_coadd_ghost=False,
        sci_band=sci_band,
        band_snrs=snrs,
        recommended_ref_band=ref_band,
    )
