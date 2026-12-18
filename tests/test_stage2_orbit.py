"""Tests for Stage 2/3 pure-stdlib 10-body barycentric orbit & cold-start LOOpO verifier."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from archcheck.stage2_orbit import (
    AU_KM,
    MU_SSB,
    MU_SUN,
    fit_orbit_10body,
    get_ephemeris,
    kepler_to_bary_state,
    predict_radec_10body,
    run_cold_start_loopo,
    state_to_bary_kepler,
    topocentric_bary_pos,
    utc_mjd_to_tdb_mjd,
    verify_orbit_bundle,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_mu_ssb_exceeds_mu_sun_and_kepler_roundtrip() -> None:
    assert MU_SSB > MU_SUN
    # Sum of planetary masses is ~0.00134 M_sun
    assert (MU_SSB / MU_SUN) == pytest.approx(1.001342, rel=1e-4)

    t0 = 60000.0
    st = kepler_to_bary_state(
        a=62.5,
        e=0.41,
        inc_deg=18.25,
        node_deg=134.7,
        peri_deg=212.4,
        M_deg=45.6,
        epoch_mjd_tdb=t0,
        t0_tdb=t0,
    )
    el = state_to_bary_kepler(st)
    assert el["a"] == pytest.approx(62.5, rel=1e-9)
    assert el["e"] == pytest.approx(0.41, abs=1e-9)
    assert el["i"] == pytest.approx(18.25, abs=1e-8)
    assert el["node"] == pytest.approx(134.7, abs=1e-8)
    assert el["peri"] == pytest.approx(212.4, abs=1e-8)
    assert el["M"] == pytest.approx(45.6, abs=1e-8)


def test_leap_second_table_transitions() -> None:
    # 2012-07-01 (MJD 56109.0): TAI-UTC jumped from 34 to 35 s
    dt_before = (utc_mjd_to_tdb_mjd(56108.5) - 56108.5) * 86400.0
    dt_after = (utc_mjd_to_tdb_mjd(56109.5) - 56109.5) * 86400.0
    assert (dt_after - dt_before) == pytest.approx(1.0, abs=0.005)
    # Post-2017: TAI-UTC=37s + 32.184s = 69.184s
    dt_2025 = (utc_mjd_to_tdb_mjd(60800.0) - 60800.0) * 86400.0
    assert dt_2025 == pytest.approx(69.184, abs=0.005)


def test_synthetic_10body_cold_start_fit_and_loopo() -> None:
    # Synthetic 4-opposition outer Solar System object
    t0_tdb = 59500.0
    true_state = kepler_to_bary_state(
        a=46.0,
        e=0.18,
        inc_deg=14.5,
        node_deg=110.0,
        peri_deg=75.0,
        M_deg=25.0,
        epoch_mjd_tdb=t0_tdb,
        t0_tdb=t0_tdb,
    )
    epochs = [
        (58300.2, "W84", "2018_W84"),
        (58305.2, "W84", "2018_W84"),
        (59030.2, "W84", "2020_W84"),
        (59038.2, "W84", "2020_W84"),
        (59760.2, "568", "2022_568"),
        (59770.2, "568", "2022_568"),
        (60490.2, "X05", "2024_X05"),
        (60505.2, "X05", "2024_X05"),
    ]
    mjds = [e[0] for e in epochs]
    stns = [e[1] for e in epochs]
    ras, decs, _, _ = predict_radec_10body(true_state, t0_tdb, mjds, stns)

    # Add tiny deterministic sub-20mas perturbations
    obs = []
    for i, (mjd, stn, opp) in enumerate(epochs):
        d_ra_as = 0.015 * math.sin(1.7 * i)
        d_dec_as = 0.015 * math.cos(2.3 * i)
        obs.append(
            {
                "mjd": mjd,
                "ra": (ras[i] + d_ra_as / (3600.0 * math.cos(math.radians(decs[i])))) % 360.0,
                "dec": decs[i] + d_dec_as / 3600.0,
                "stn": stn,
                "sig": 0.08,
                "opp": opp,
            }
        )

    fit = fit_orbit_10body(obs, init_state=None)
    assert fit.success
    assert fit.rms_1d_as < 0.05
    assert fit.chi2_dof < 1.0
    assert fit.elements_bary["a"] == pytest.approx(46.0, abs=0.05)
    assert fit.elements_bary["e"] == pytest.approx(0.18, abs=0.002)
    assert fit.elements_bary["i"] == pytest.approx(14.5, abs=0.01)

    holdouts = run_cold_start_loopo(obs)
    assert len(holdouts) == 4
    assert all(h["cold_start"] is True for h in holdouts)
    assert all(h["max_blind_miss_as"] < 0.25 for h in holdouts)


def test_topocentric_w84_matches_astropy_itrs_gcrs_sub_km() -> None:
    # Independent Astropy ITRS -> GCRS reference geocentric vector [km] for W84 at J2025.0 (MJD 60676.0 UTC)
    ref_gcrs_km = (4784.241948350777, 2741.2981038834837, -3199.4667123154723)
    ep = get_ephemeris()
    pos_w84, t_tdb = topocentric_bary_pos(60676.0, "W84", ephem=ep)
    pos_500, _ = topocentric_bary_pos(60676.0, "500", ephem=ep)
    topo_km = tuple((pos_w84[k] - pos_500[k]) * AU_KM for k in range(3))
    err_km = math.sqrt(sum((topo_km[k] - ref_gcrs_km[k]) ** 2 for k in range(3)))
    assert err_km < 1.0, f"W84 GCRS topocentric offset error {err_km:.3f} km >= 1.0 km"


def test_real_audited_2025_or345_and_2026_eo139_bundles() -> None:
    res_or345 = verify_orbit_bundle(EXAMPLES_DIR / "2025_OR345_orbit_bundle.json")
    assert res_or345["passed"] is True
    assert res_or345["fit"]["n_obs"] == 22
    assert res_or345["fit"]["rms_1d_as"] < 0.25
    assert res_or345["fit"]["elements_bary"]["a"] == pytest.approx(107.22, abs=0.3)
    assert len(res_or345["loopo_holdouts"]) == 4

    res_eo139 = verify_orbit_bundle(EXAMPLES_DIR / "2026_EO139_orbit_bundle.json")
    assert res_eo139["passed"] is True
    assert res_eo139["fit"]["n_obs"] == 15
    assert res_eo139["fit"]["rms_1d_as"] < 0.20
    assert res_eo139["fit"]["elements_bary"]["a"] == pytest.approx(117.28, abs=0.5)
    assert len(res_eo139["loopo_holdouts"]) == 5
