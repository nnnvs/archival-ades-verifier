"""CLI smoke and integration tests for ``ades-archcheck``."""

from __future__ import annotations

import json
from pathlib import Path

from archcheck.cli import main

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_cli_lint_passes_real_examples(capsys: object) -> None:
    rc = main(
        [
            "lint",
            str(EXAMPLES_DIR / "2025_OR345_W84_clean5.psv"),
            str(EXAMPLES_DIR / "2026_EO139_W84_clean4.psv"),
            "--strict-public",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "[PASS]" in out
    assert "2025 OR345" in out
    assert "2026 EO139" in out


def test_cli_lint_fails_broken_psv(tmp_path: Path, capsys: object) -> None:
    bad_psv = tmp_path / "broken.psv"
    bad_psv.write_text(
        "# version=2022\n"
        "# observatory\n! mpcCode W84\n"
        "# submitter\n! name N. V. Sharma\n"
        "# observers\n! name Jane Doe\n"
        "# measurers\n! name N. V. Sharma\n"
        "provID|stn|mode|obsTime|ra|dec|astCat|mag|band|photCat\n"
        "2025 OR345|W84|CCD|2022-08-25T06:25:25.55|348.0|+0.05|Gaia3|23.5|SDSSr|LSDR10\n",
        encoding="utf-8",
    )
    rc = main(["lint", str(bad_psv), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert payload["passed"] is False
    codes = {e["code"] for e in payload["errors"]}
    assert {"UNINITIALED_NAME", "INVALID_OBSTIME", "INVALID_BAND", "INVALID_PHOTCAT"}.issubset(codes)


def test_cli_lint_missing_file_json_no_crash(tmp_path: Path, capsys: object) -> None:
    missing = tmp_path / "does_not_exist.psv"
    rc = main(["lint", str(missing), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert payload["passed"] is False
    assert payload["errors"][0]["code"] == "FILE_NOT_FOUND"


def test_cli_verify_orbit_json(capsys: object) -> None:
    rc = main(
        [
            "verify-orbit",
            str(EXAMPLES_DIR / "2025_OR345_orbit_bundle.json"),
            "--no-loopo",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert payload["passed"] is True
    assert payload["designation"] == "2025 OR345"
    assert payload["fit"]["rms_1d_as"] < 0.25


def test_cli_report_psv_and_orbit(capsys: object) -> None:
    rc = main(
        [
            "report",
            str(EXAMPLES_DIR / "2026_EO139_W84_clean4.psv"),
            "--orbit",
            str(EXAMPLES_DIR / "2026_EO139_orbit_bundle.json"),
            "--no-loopo",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "ARCHIVAL ADES PRE-SUBMISSION VALIDATION REPORT" in out
    assert "OVERALL VERDICT: PASS" in out
