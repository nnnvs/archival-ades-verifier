"""Tests for Stage 0 ADES 2022 schema, attribution, and hygiene linter."""

from __future__ import annotations

from pathlib import Path

from archcheck.ades_lint import lint_ades_psv, lint_ades_text

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

VALID_BASE_PSV = """\
# version=2022
# observatory
! mpcCode W84
# submitter
! name N. V. Sharma
# observers
! name F. Beutler
! name C. Lidman
# measurers
! name N. V. Sharma
# comment
! line Archival DECam precovery verified with local Gaia DR3 quadratic WCS.
provID|stn|mode|obsTime|ra|dec|rmsRA|rmsDec|astCat|mag|rmsMag|band|photCat|logSNR|remarks
2025 OR345|W84|CCD|2022-08-25T06:25:25.55Z|348.0256823|+0.0545304|0.047|0.047|Gaia3|23.59|0.14|V|Gaia3|0.923|DECam exp=1125147 SNR=8.38
2025 OR345|W84|CCD|2022-08-29T04:35:43.05Z|347.9546561|+0.0242810|0.082|0.082|Gaia3|23.88|0.20|V|Gaia3|0.749|DECam exp=1126673 SNR=5.61
"""


def test_real_examples_pass_cleanly() -> None:
    for fn in ("2025_OR345_W84_clean5.psv", "2026_EO139_W84_clean4.psv"):
        res = lint_ades_psv(EXAMPLES_DIR / fn, strict_public=True)
        assert res.passed, f"{fn} failed: {res.errors}"
        assert res.errors == []
        assert res.warnings == []
        assert res.observatory_code == "W84"
        assert res.n_rows >= 4


def test_valid_baseline_passes() -> None:
    res = lint_ades_text(VALID_BASE_PSV)
    assert res.passed
    assert res.n_rows == 2
    assert res.observers == ["F. Beutler", "C. Lidman"]


def test_accepts_vr_and_rejects_invalid_or_disallowed_bands() -> None:
    # "VR" is officially allowed=true in the live MPC mag-band API (DECam wide)
    vr_psv = VALID_BASE_PSV.replace("|V|Gaia3|", "|VR|Gaia3|", 1)
    res_vr = lint_ades_text(vr_psv)
    assert res_vr.passed, f"Expected VR band to pass, got {res_vr.errors}"

    # Non-existent and MPC-disallowed (allowed=false) bands must be rejected
    for bad_band in ("SDSSr", "clear", "N", "T"):
        bad = VALID_BASE_PSV.replace("|V|Gaia3|", f"|{bad_band}|Gaia3|", 1)
        res = lint_ades_text(bad)
        assert not res.passed, f"Expected {bad_band!r} to fail"
        assert "INVALID_BAND" in {e.code for e in res.errors}


def test_warns_on_deprecated_catalog_code() -> None:
    dep = VALID_BASE_PSV.replace("|Gaia3|23.59|", "|USNOA2|23.59|", 1)
    res = lint_ades_text(dep)
    assert res.passed
    assert "DEPRECATED_ASTCAT" in {w.code for w in res.warnings}


def test_rejects_lsdr10_photcat_and_astcat() -> None:
    bad_phot = VALID_BASE_PSV.replace("|V|Gaia3|", "|V|LSDR10|", 1)
    res1 = lint_ades_text(bad_phot)
    assert not res1.passed
    assert "INVALID_PHOTCAT" in {e.code for e in res1.errors}

    bad_ast = VALID_BASE_PSV.replace("|Gaia3|23.59|", "|LSDR10|23.59|", 1)
    res2 = lint_ades_text(bad_ast)
    assert not res2.passed
    assert "INVALID_ASTCAT" in {e.code for e in res2.errors}


def test_rejects_uninitialed_comma_joined_and_duplicate_observers() -> None:
    uninit = VALID_BASE_PSV.replace("! name F. Beutler", "! name Florian Beutler")
    res1 = lint_ades_text(uninit)
    assert not res1.passed
    assert "UNINITIALED_NAME" in {e.code for e in res1.errors}

    comma = VALID_BASE_PSV.replace("! name F. Beutler", "! name F. Beutler, A. Palmese")
    res2 = lint_ades_text(comma)
    assert not res2.passed
    assert "MULTI_PERSON_NAME" in {e.code for e in res2.errors}

    dup = VALID_BASE_PSV.replace("! name C. Lidman", "! name F. Beutler")
    res3 = lint_ades_text(dup)
    assert not res3.passed
    assert "DUPLICATE_OBSERVER" in {e.code for e in res3.errors}


def test_rejects_missing_z_in_obstime() -> None:
    bad = VALID_BASE_PSV.replace("2022-08-25T06:25:25.55Z", "2022-08-25T06:25:25.55")
    res = lint_ades_text(bad)
    assert not res.passed
    assert "INVALID_OBSTIME" in {e.code for e in res.errors}


def test_rejects_comment_over_100_chars() -> None:
    long_line = "! line " + ("x" * 105)
    bad = VALID_BASE_PSV.replace(
        "! line Archival DECam precovery verified with local Gaia DR3 quadratic WCS.",
        long_line,
    )
    res = lint_ades_text(bad)
    assert not res.passed
    assert "COMMENT_TOO_LONG" in {e.code for e in res.errors}


def test_rejects_crlf_and_bad_version() -> None:
    crlf = VALID_BASE_PSV.replace("\n", "\r\n")
    res1 = lint_ades_text(crlf)
    assert not res1.passed
    assert "CRLF_LINE_ENDINGS" in {e.code for e in res1.errors}

    old_ver = VALID_BASE_PSV.replace("# version=2022", "# version=2017")
    res2 = lint_ades_text(old_ver)
    assert not res2.passed
    assert "BAD_VERSION_HEADER" in {e.code for e in res2.errors}


def test_rejects_missing_measurers() -> None:
    bad = VALID_BASE_PSV.replace("# measurers\n! name N. V. Sharma\n", "")
    res = lint_ades_text(bad)
    assert not res.passed
    assert "MISSING_MEASURERS" in {e.code for e in res.errors}


def test_rejects_logsnr_natural_log_mismatch() -> None:
    # ln(8.38) = 2.126 instead of log10(8.38) = 0.923
    bad = VALID_BASE_PSV.replace("|0.923|", "|2.126|", 1)
    res = lint_ades_text(bad)
    assert not res.passed
    assert "LOGSNR_MISMATCH" in {e.code for e in res.errors}


def test_rejects_duplicate_epoch() -> None:
    dup_row = (
        "2025 OR345|W84|CCD|2022-08-25T06:25:25.90Z|348.0256820|+0.0545300"
        "|0.047|0.047|Gaia3|23.59|0.14|V|Gaia3|0.923|DECam exp=1125147 SNR=8.38\n"
    )
    res = lint_ades_text(VALID_BASE_PSV + dup_row)
    assert not res.passed
    assert "DUPLICATE_EPOCH" in {e.code for e in res.errors}
