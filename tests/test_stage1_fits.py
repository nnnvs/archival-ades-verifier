"""Tests for Stage 1 MPC Path B exposure, EXTNAME HDU, WCS, PSF & moving checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.io import fits

from archcheck.stage1_fits import (
    classify_moving_vs_static,
    compute_mid_exposure_mjd,
    fit_local_quadratic_wcs,
    gnomonic_deproject,
    match_ccd_hdu_by_extname,
    measure_source_psf_and_snr,
    mjd_to_isot_z,
    propagate_gaia_dr3_stars,
    verify_mid_exposure_time,
)


def _make_synthetic_wcs_header(
    extname: str,
    crval1: float,
    crval2: float,
    nx: int = 200,
    ny: int = 200,
    scale_deg: float = 0.263 / 3600.0,
) -> fits.Header:
    hdr = fits.Header()
    hdr["EXTNAME"] = extname
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = crval1
    hdr["CRVAL2"] = crval2
    hdr["CRPIX1"] = nx / 2.0 + 0.5
    hdr["CRPIX2"] = ny / 2.0 + 0.5
    hdr["CD1_1"] = -scale_deg
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = scale_deg
    return hdr


# ---------------------------------------------------------------------------
# 1a. Mid-exposure UTC verification
# ---------------------------------------------------------------------------


def test_mid_exposure_time_exact_and_bug_diagnoses() -> None:
    date_obs = "2022-08-25T06:24:50.55"
    exptime = 70.0  # mid = +35.0s -> 06:25:25.55Z
    mjd_mid = compute_mid_exposure_mjd(date_obs, exptime)
    assert mjd_to_isot_z(mjd_mid) == "2022-08-25T06:25:25.55Z"

    ok = verify_mid_exposure_time("2022-08-25T06:25:25.55Z", date_obs, exptime)
    assert ok.passed and ok.diagnosis == "OK" and abs(ok.offset_s) < 0.01

    start_bug = verify_mid_exposure_time("2022-08-25T06:24:50.55Z", date_obs, exptime)
    assert not start_bug.passed and start_bug.diagnosis == "START_OF_EXPOSURE_BUG"

    end_bug = verify_mid_exposure_time("2022-08-25T06:26:00.55Z", date_obs, exptime)
    assert not end_bug.passed and end_bug.diagnosis == "END_OF_EXPOSURE_BUG"

    caldat_bug = verify_mid_exposure_time("2022-08-24T06:25:25.55Z", date_obs, exptime)
    assert not caldat_bug.passed and caldat_bug.diagnosis == "CALDAT_DAY_OFFSET_BUG"


# ---------------------------------------------------------------------------
# 1b. Strict EXTNAME HDU matching (immune to DECam S30 HDU-index shift)
# ---------------------------------------------------------------------------


def test_extname_hdu_matching_immune_to_missing_s30_shift() -> None:
    phdr = fits.Header()
    phdr["DATE-OBS"] = "2018-09-14T03:20:40.18"
    phdr["EXPTIME"] = 42.0
    phdr["FILTER"] = "r DECam SDSS"
    primary = fits.PrimaryHDU(header=phdr)

    # Simulate DECam exposure missing S30 (so S25 shifts to HDU index 2 instead of 3)
    h_s29 = fits.ImageHDU(
        data=np.zeros((200, 200), dtype=np.float32),
        header=_make_synthetic_wcs_header("S29", 340.50, -2.08),
    )
    h_s25 = fits.ImageHDU(
        data=np.ones((200, 200), dtype=np.float32) * 42.0,
        header=_make_synthetic_wcs_header("S25", 340.96, -2.09),
    )
    hdul = fits.HDUList([primary, h_s29, h_s25])

    # Target inside S25
    matched = match_ccd_hdu_by_extname(hdul, 340.96, -2.09, expected_extname="S25")
    assert matched is not None
    assert matched.extname == "S25"
    assert matched.hdu_index == 2
    assert abs(matched.x0 - 99.5) < 0.5
    assert matched.mjd_mid == pytest.approx(compute_mid_exposure_mjd("2018-09-14T03:20:40.18", 42.0))

    # Wrong EXTNAME rejected even though coordinate is in the FITS file
    assert match_ccd_hdu_by_extname(hdul, 340.96, -2.09, expected_extname="S29") is None

    # Inter-CCD chip gap coordinate rejected
    assert match_ccd_hdu_by_extname(hdul, 340.73, -2.085) is None


# ---------------------------------------------------------------------------
# 1b. Local Gaia DR3 quadratic WCS on synthetic distorted field
# ---------------------------------------------------------------------------


def test_local_quadratic_wcs_recovers_megacam_corner_distortion() -> None:
    rng = np.random.default_rng(2026)
    nx, ny = 2048, 4096
    ra0, dec0 = 155.20, 1.15
    pix_scale_as = 0.263
    mjd_epoch = 60100.0  # ~7.4 yr after Gaia DR3 J2016.0

    # True distorted mapping: linear + 0.38" quadratic pincushion/barrel terms at CCD corners
    def true_xi_eta(x: float, y: float) -> tuple[float, float]:
        xn = (x - nx / 2.0) / (nx / 2.0)
        yn = (y - ny / 2.0) / (ny / 2.0)
        xi = -pix_scale_as * (x - nx / 2.0) + 0.32 * xn * xn + 0.18 * xn * yn - 0.14 * yn * yn
        eta = pix_scale_as * (y - ny / 2.0) - 0.15 * xn * xn + 0.22 * xn * yn + 0.28 * yn * yn
        return xi, eta

    # Generate 45 synthetic Gaia DR3 stars with realistic proper motion
    stars_dr3 = []
    dt_yr = (mjd_epoch - 57388.5) / 365.25
    for _ in range(45):
        x = float(rng.uniform(40, nx - 40))
        y = float(rng.uniform(40, ny - 40))
        xi_true, eta_true = true_xi_eta(x, y)
        ra_ep, dec_ep = gnomonic_deproject(xi_true, eta_true, ra0, dec0)
        pmra = float(rng.uniform(-25.0, 25.0))
        pmdec = float(rng.uniform(-25.0, 25.0))
        cosd = math.cos(math.radians(dec_ep))
        # Back-propagate to J2016.0 catalog epoch
        ra_2016 = (ra_ep - (pmra / (3.6e6 * cosd)) * dt_yr) % 360.0
        dec_2016 = dec_ep - (pmdec / 3.6e6) * dt_yr
        stars_dr3.append(
            {
                "x": x + float(rng.normal(0.0, 0.03)),  # ~8 mas centroid noise
                "y": y + float(rng.normal(0.0, 0.03)),
                "ra": ra_2016,
                "dec": dec_2016,
                "pmra": pmra,
                "pmdec": pmdec,
            }
        )

    propagated = propagate_gaia_dr3_stars(stars_dr3, mjd_epoch)
    wcs_fit = fit_local_quadratic_wcs(propagated, nx, ny, ra0, dec0, deg=2)

    assert wcs_fit.n_kept >= 40
    # Linear WCS suffers > 0.09" 1D LOO RMS (and > 0.25" at corners); deg=2 recovers < 0.02"!
    assert wcs_fit.linear_loo_1d_as is not None and wcs_fit.linear_loo_1d_as > 0.09
    assert wcs_fit.loo_1d_as < 0.020

    # Compare linear vs quadratic WCS corner recovery
    wcs_lin = fit_local_quadratic_wcs(propagated, nx, ny, ra0, dec0, deg=1)
    cx, cy = 1980.0, 3980.0
    xi_c, eta_c = true_xi_eta(cx, cy)
    ra_true, dec_true = gnomonic_deproject(xi_c, eta_c, ra0, dec0)

    ra_lin, dec_lin = wcs_lin.pix_to_icrs(cx, cy)
    err_lin = math.hypot(
        ((ra_lin - ra_true + 180.0) % 360.0 - 180.0) * math.cos(math.radians(dec_true)) * 3600.0,
        (dec_lin - dec_true) * 3600.0,
    )
    assert err_lin > 0.25

    ra_fit, dec_fit = wcs_fit.pix_to_icrs(cx, cy)
    dra_as = ((ra_fit - ra_true + 180.0) % 360.0 - 180.0) * math.cos(math.radians(dec_true)) * 3600.0
    ddec_as = (dec_fit - dec_true) * 3600.0
    assert math.hypot(dra_as, ddec_as) < 0.025


# ---------------------------------------------------------------------------
# 1c. PSF & Signal Quality gates (clean PSF vs cosmic ray / trail / edge / bleed)
# ---------------------------------------------------------------------------


def _make_background(shape: tuple[int, int] = (120, 120), seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(1000.0, 10.0, size=shape)


def test_psf_quality_accepts_clean_source_and_rejects_artifacts() -> None:
    star_fwhm = 4.2
    sig = star_fwhm / 2.35482
    yy, xx = np.mgrid[0:120, 0:120]

    # 1. Clean stellar-PSF detection at (60, 60)
    img = _make_background()
    img += 75.0 * np.exp(-0.5 * ((xx - 60.0) ** 2 + (yy - 60.0) ** 2) / (sig * sig))
    star_pkfrac = 1.0 / (2.0 * math.pi * sig * sig)
    clean = measure_source_psf_and_snr(img, 60.0, 60.0, star_fwhm, star_pkfrac=star_pkfrac)
    assert clean.passed, f"Expected clean source to pass, got flags={clean.flags}"
    assert clean.snr_opt > 10.0
    assert clean.snr_emp > 8.0
    assert 0.85 <= clean.fwhm_ratio <= 1.15
    assert clean.ellip < 0.20

    # 2. Single-pixel cosmic ray spike
    img_cr = _make_background(seed=8)
    img_cr[60, 60] += 400.0
    cr = measure_source_psf_and_snr(img_cr, 60.0, 60.0, star_fwhm, star_pkfrac=star_pkfrac)
    assert not cr.passed
    assert any("COSMIC_RAY" in f for f in cr.flags)

    # 3. Elongated streak / bleed trail
    img_tr = _make_background(seed=9)
    img_tr += 80.0 * np.exp(-0.5 * (((xx - 60.0) / 5.5) ** 2 + ((yy - 60.0) / 1.3) ** 2))
    tr = measure_source_psf_and_snr(img_tr, 60.0, 60.0, star_fwhm, star_pkfrac=star_pkfrac)
    assert not tr.passed
    assert "ELONGATED_OR_TRAIL" in tr.flags

    # 4. Edge-proximate artifact
    img_edge = _make_background(seed=10)
    img_edge += 80.0 * np.exp(-0.5 * ((xx - 5.0) ** 2 + (yy - 60.0) ** 2) / (sig * sig))
    edge = measure_source_psf_and_snr(img_edge, 5.0, 60.0, star_fwhm)
    assert not edge.passed
    assert "EDGE_ARTIFACT" in edge.flags

    # 5. Adjacent saturated star bleed
    img_sat = img.copy()
    img_sat[60, 66] = 65000.0
    sat = measure_source_psf_and_snr(img_sat, 60.0, 60.0, star_fwhm)
    assert not sat.passed
    assert "BLEED_OR_SATURATION" in sat.flags


# ---------------------------------------------------------------------------
# 1d. Moving-object vs self-coadd ghost vs static star classifier
# ---------------------------------------------------------------------------


def test_moving_vs_self_coadd_ghost_vs_static_source() -> None:
    # 1. All 4 DR10 bands blank -> clean moving object
    blank = classify_moving_vs_static({"g": -1.1, "r": 0.4, "i": -0.7, "z": 0.9}, sci_band="r")
    assert blank.is_moving is True
    assert blank.verdict == "ALL_BLANK"
    assert blank.self_coadd_ghost is False

    # 2. Same-band DR10 self-coadd ghost (DECam r-band exposure stacked into DR10 r coadd, g/i/z blank)
    ghost = classify_moving_vs_static({"g": 0.3, "r": 6.4, "i": -0.8, "z": 0.5}, sci_band="r")
    assert ghost.is_moving is True
    assert ghost.verdict == "SELF_COADD_GHOST"
    assert ghost.self_coadd_ghost is True
    assert ghost.recommended_ref_band in ("g", "i", "z")

    # 3. Real stationary star/galaxy present across bands -> rejected!
    star = classify_moving_vs_static({"g": 12.1, "r": 18.5, "i": 16.4, "z": 14.9}, sci_band="r")
    assert star.is_moving is False
    assert star.verdict == "STATIC_SOURCE"
    assert star.self_coadd_ghost is False

    # 4. Faint red static galaxy (blank in g, visible in r and i) -> rejected!
    red_gal = classify_moving_vs_static({"g": 0.8, "r": 5.2, "i": 7.1, "z": 6.0}, sci_band="r")
    assert red_gal.is_moving is False
    assert red_gal.verdict == "STATIC_SOURCE"

    # 5. Cutout array mode: synthetic r-band ghost cutout + blank g-band cutout
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:61, 0:61]
    cut_g = rng.normal(0.0, 1.0, (61, 61))
    cut_r = rng.normal(0.0, 1.0, (61, 61)) + 3.5 * np.exp(-0.5 * ((xx - 30) ** 2 + (yy - 30) ** 2) / 2.5)
    res_cut = classify_moving_vs_static(sci_band="r", ref_cutouts={"g": cut_g, "r": cut_r})
    assert res_cut.is_moving is True
    assert res_cut.verdict == "SELF_COADD_GHOST"
    assert res_cut.self_coadd_ghost is True

    # 6. No reference coverage -> undecided
    uncov = classify_moving_vs_static({}, sci_band="r")
    assert uncov.covered is False
    assert uncov.is_moving is None
    assert uncov.verdict == "UNDECIDED_NO_REFERENCE"
