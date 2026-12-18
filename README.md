# archival-ades-verifier (`archcheck`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![Core: Stdlib Only](https://img.shields.io/badge/core-stdlib%20only-informational.svg)](pyproject.toml)

An independent, standalone, reproducible Python pre-submission verification suite modeled on the **IAU Minor Planet Center (MPC) Stage 1–3 Archival Observation Validation specification** ([*How archival observations are validated*](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-archival-observations-are-validated/)), paired with a strict **Stage 0 ADES 2022 schema & attribution linter** synced to MPC's live `mag-band` and `catalog-codes` APIs.

> **Scope & Relationship to MPC's Internal Validation Chain**
>
> `archival-ades-verifier` is an **independent, unofficial community pre-submission verification tool** (distinct from the MPC's own internal `archcheck` service in `mpc-public`). Passing checks in this tool does **not** constitute MPC acceptance, archival submitter verification, attribution, or orbit confirmation.
>
> **Exact scope boundary:**
> - **Stage 0 (`ades_lint.py`):** Local ADES 2022 PSV schema, attribution, and hygiene linting against MPC's live `mag-band` (56 allowed bands, including `VR`) and `catalog-codes` (70 official codes) API tables.
> - **Stage 1 (`stage1_fits.py`):** Local MPC Path B checks on user-supplied FITS cutouts, Gaia DR3 star lists, and reference stacks (mid-exposure UTC, `EXTNAME` HDU matching, `deg=2` Gaia DR3 WCS + Hat-matrix LOO, PSF/SNR artifact gates, and 4-band static-sky / self-coadd ghost classification). It does **not** perform live primary-archive queries or Path A `obsSubID` catalogue lookups.
> - **Stage 2/3 (`stage2_orbit.py`):** Offline 10-body Solar System barycentric (`MU_SSB`, JPL DE441 J2020.0 + 1PN GR + 0.5-day RK4 substeps + GMST / IAU 1976 Lieske topocentric parallax) orbit fitting and cold-start Leave-One-Opposition-Out (LOOpO) verification on a supplied observation bundle. It does **not** perform MPC-wide catalog attribution or ITF linkage acceptance.

Core **Stage 0** and **Stage 2/3** run on **100% pure Python standard library** with zero network calls and zero third-party packages. Optional **Stage 1** FITS pixel, WCS, PSF, and static-sky cutout checks use `numpy`, `astropy`, and `scipy` via `pip install ".[fits]"`.

---

## Mapping to MPC's Conceptual Validation Chain

```mermaid
flowchart TD
    IN["Archival ADES 2022 PSV Submission<br/>(obscode, UTC mid-time, RA/Dec, mag)"] --> S0
    subgraph S0 ["Stage 0 — Local ADES 2022 Schema & Attribution (ades_lint.py)"]
        S0a["# version=2022, LF endings, # submitter / # measurers separation,<br/>initialed single-person # observers, MPC mag-band & catalog-codes checks,<br/>trailing 'Z' UTC obsTime, comment <= 100 chars, log10(SNR) & duplicate-epoch checks"]
    end
    S0 --> S1
    subgraph S1 ["Stage 1 — Local Path B Exposure/Pixel Checks (stage1_fits.py)"]
        S1a["1a. Exposure & Mid-Time: DATE-OBS + 0.5 * EXPTIME<br/>(flags start-of-exposure & caldat -1 d bugs)"]
        S1b["1b. Coverage & Local Gaia DR3 Quadratic WCS:<br/>strict EXTNAME HDU match + PM-propagated deg=2 WCS (Hat-matrix LOO)"]
        S1c["1c. Signal & PSF Quality: SNR_opt, SNR_emp vs maxNeg, SNR_ap,<br/>FWHM ratio, ellipticity, peak fraction, edge & bleed-trail gates"]
        S1d["1d. Moving & Self-Coadd Ghost Check:<br/>4-band (g/r/i/z) static reference check distinguishing DR10 ghosts from stars"]
        S1a --> S1b --> S1c --> S1d
    end
    S1 --> S23
    subgraph S23 ["Stage 2/3 — Local Bundle Orbit & LOOpO Audit (stage2_orbit.py, Pure Stdlib)"]
        S2a["10-body barycentric N-body fit (Sun + 8 planets + Pluto, DE441 J2020.0 + 1PN GR,<br/>MU_SSB elements, light-time iteration, GMST + Lieske topocentric parallax)"]
        S3a["True cold-start Leave-One-Opposition-Out (LOOpO) blind holdout verification"]
        S2a --> S3a
    end
    S23 --> OK(["Reproducible Pre-Submission Audit Report (JSON / CLI)"])
```

### Conventions & Metric Definitions

- **Astrometric residuals (`O - C`):** `dra_as = (RA_obs - RA_pred) * cos(Dec_obs) * 3600`, `ddec_as = (Dec_obs - Dec_pred) * 3600`, and `tot_as = hypot(dra_as, ddec_as)`.
- **`RMS_1D` vs `RMS_2D`:** `RMS_1D = sqrt(sum(dra^2 + ddec^2) / (2 * N))` (per-coordinate 1D RMS across `2N` scalar components), and `RMS_2D = sqrt(sum(dra^2 + ddec^2) / N) = sqrt(2) * RMS_1D` (2D radial sky-plane RMS).
- **Barycentric Keplerian elements (`MU_SSB`):** Computed in J2000 ecliptic coordinates around the Solar System Barycenter using total 10-body gravitational parameter `MU_SSB = sum(GM_i)` (not heliocentric `MU_SUN`), propagated from JPL **DE441 J2020.0** (MJD `58849.0` TDB) initial states.
- **`logSNR`:** Base-10 logarithm `log10(SNR)` per MPC ADES 2022 (cross-checked against any `SNR=<val>` tag in `remarks` to catch accidental natural-log `ln(SNR)` entries).

---

## Installation

Core verifier (Stage 0 ADES linter + Stage 2/3 pure-stdlib 10-body orbit verifier — zero dependencies):

```bash
pip install -e .
```

With optional Stage 1 FITS pixel/WCS/PSF verification extras (`numpy`, `astropy`, `scipy`):

```bash
pip install -e ".[fits]"
```

With test suite dependencies:

```bash
pip install -e ".[fits,dev]"
pytest -v
```

---

## CLI Quickstart

### 1. Stage 0 — Lint ADES 2022 PSV files

```bash
ades-archcheck lint examples/2025_OR345_W84_clean5.psv examples/2026_EO139_W84_clean4.psv --strict-public
```

Flags common archival submission defects before upload:
- Invalid or MPC-disallowed tokens (e.g., non-MPC catalogues like `LSDR10`, non-standard bands like `SDSSr`/`clear`, or MPC-disallowed bands `N`/`T`, while accepting all 56 officially allowed MPC bands including DECam `VR`, and warning on MPC-deprecated catalogue codes).
- Missing `# version=2022`, CRLF line endings, or `# comment` lines `> 100` characters.
- Missing `# submitter` / `# measurers` separation, comma-joined or duplicate `# observers`, or un-initialed observer names.
- Missing trailing `Z` on UTC `obsTime`, duplicate epochs (`<= 1 s`), or `logSNR` vs `remarks` `SNR=` mismatches (`log10` vs `ln`).

### 2. Stage 2/3 — Verify 10-Body Barycentric Orbit & Cold-Start LOOpO

```bash
ades-archcheck verify-orbit examples/2025_OR345_orbit_bundle.json
ades-archcheck verify-orbit examples/2026_EO139_orbit_bundle.json
```

### 3. Unified Pre-Submission Validation Report

```bash
ades-archcheck report examples/2025_OR345_W84_clean5.psv --orbit examples/2025_OR345_orbit_bundle.json
```

Add `--json` to any subcommand for machine-readable CI/pipeline output.

---

## Stage 1 FITS Python API (`archcheck.stage1_fits`)

```python
from archcheck.stage1_fits import (
    verify_mid_exposure_time,
    match_ccd_hdu_by_extname,
    propagate_gaia_dr3_stars,
    fit_local_quadratic_wcs,
    measure_source_psf_and_snr,
    classify_moving_vs_static,
)

# 1a. Verify UTC mid-exposure (catches start-of-exposure and caldat -1 d bugs)
tchk = verify_mid_exposure_time("2022-08-25T06:25:25.55Z", "2022-08-25T06:24:50.55", 70.0)
assert tchk.passed and tchk.diagnosis == "OK"

# 1b. Match CCD strictly by EXTNAME + WCS containment (immune to missing-S30 HDU shifts)
ccd = match_ccd_hdu_by_extname("decam_instcal.fits.fz", ra_deg=348.02568, dec_deg=0.05453, expected_extname="S4")

# 1d. Distinguish same-band Legacy Survey DR10 self-coadd ghosts from static stars
mv = classify_moving_vs_static({"g": 0.3, "r": 6.4, "i": -0.8, "z": 0.5}, sci_band="r")
assert mv.is_moving is True and mv.self_coadd_ghost is True
```

---

## Example Verified Output (`2025 OR345` & `2026 EO139`)

Real audited DECam (`W84`) archival precovery examples bundled in `examples/` (combining public MPC Rubin `X05` discovery astrometry with audited `W84` archival measurements), verified offline under pure Python stdlib. Note that `examples/2025_OR345_orbit_bundle.json` contains the 2-facility `W84 + X05` subset (`22` observations, `a = 107.22 AU`, compared to `a = 107.25 AU` when also including the 2023 Subaru `T09` tracklet noted in the PSV comment).

```text
[PASS] Stage 2/3 10-Body Barycentric Orbit Verification: 2025 OR345
  Astrometry  : n=22 obs | arc=6.954 yr (2540.1 d)
  Residuals   : RMS_1D=0.1614" | RMS_2D=0.2283" | Max_2D=0.6714" | chi2/dof=1.167 (dof=38)
  Bary (MU_SSB): a=107.21821 AU | e=0.68031 | q=34.27644 AU | Q=180.160 AU | i=7.9714 deg | P=1109.48 yr
  Checks      : fit_converged=OK, rms_1d_ok=OK, chi2_dof_ok=OK, loopo_ok=OK
  Cold-Start LOOpO Holdouts:
    - hold 2018_W84_archival : n_train=21, n_held= 1 | med_miss=0.2681", max_miss=0.2681"
    - hold 2022_W84_archival : n_train=19, n_held= 3 | med_miss=0.0441", max_miss=0.1391"
    - hold 2023_W84_archival : n_train=21, n_held= 1 | med_miss=0.0829", max_miss=0.0829"
    - hold 2025_X05          : n_train= 5, n_held=17 | med_miss=0.4762", max_miss=1.1298"
```

```text
[PASS] Stage 2/3 10-Body Barycentric Orbit Verification: 2026 EO139
  Astrometry  : n=15 obs | arc=11.184 yr (4084.9 d)
  Residuals   : RMS_1D=0.1098" | RMS_2D=0.1553" | Max_2D=0.2390" | chi2/dof=1.546 (dof=24)
  Bary (MU_SSB): a=117.28511 AU | e=0.64697 | q=41.40572 AU | Q=193.165 AU | i=34.0383 deg | P=1269.35 yr
  Checks      : fit_converged=OK, rms_1d_ok=OK, chi2_dof_ok=OK, loopo_ok=OK
  Cold-Start LOOpO Holdouts:
    - hold 2015_W84_archival : n_train=14, n_held= 1 | med_miss=0.3557", max_miss=0.3557"
    - hold 2016_W84_archival : n_train=14, n_held= 1 | med_miss=0.3679", max_miss=0.3679"
    - hold 2017_W84_archival : n_train=14, n_held= 1 | med_miss=0.3754", max_miss=0.3754"
    - hold 2023_W84_archival : n_train=14, n_held= 1 | med_miss=0.2078", max_miss=0.2078"
    - hold 2026_X05          : n_train= 4, n_held=11 | med_miss=0.4382", max_miss=0.7084"
```

---

## Citation & License

If you use `archival-ades-verifier` in archival precovery validation or MPC pre-submission checks, please cite:

- **Author:** Nikhil Vinay Sharma (ORCID: [0009-0007-9457-0096](https://orcid.org/0009-0007-9457-0096))
- **Repository:** <https://github.com/nnnvs/archival-ades-verifier>
- **License:** MIT License (see [LICENSE](LICENSE))
