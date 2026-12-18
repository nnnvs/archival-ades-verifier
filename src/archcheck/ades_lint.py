"""Stage 0: IAU MPC ADES 2022 PSV Schema, Attribution & Hygiene Linter.

Pure Python standard-library validator for ADES 2022 Pipe-Separated Value (PSV)
archival astrometry submissions prior to MPC Stage 1-3 verification.

Checks enforced:
  - Header version ``# version=2022`` and strict LF (``\\n``) line endings.
  - Required metadata blocks (``# observatory``, ``# submitter``,
    ``# observers``, ``# measurers``) with clear submitter/measurer separation.
  - Single-person, initialed ``# observers`` entries (rejects comma/semicolon
    joins, duplicates, and missing initials).
  - Official MPC ADES 2022 ``astCat``, ``photCat``, ``band``, and ``mode``
    tokens synced to the live MPC ``mag-band`` and ``catalog-codes`` APIs
    (rejecting invalid/disallowed tokens such as ``LSDR10``, ``SDSSr``, ``N``,
    or ``T``, while accepting valid MPC bands including ``VR``).
  - Strict ISO-8601 UTC ``obsTime`` strings with trailing ``Z``.
  - ``# comment`` line lengths ``<= 100`` characters.
  - ``logSNR`` validity and cross-check against any ``SNR=<val>`` token in
    ``remarks`` (detecting natural-log or stale-value mismatches).
  - Coordinate/uncertainty bounds and duplicate-epoch detection.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Official MPC ADES 2022 astrometric / photometric catalogue tokens
# Synced to live POST https://data.minorplanetcenter.net/api/catalog-codes (70 codes)
VALID_CATALOG_CODES: frozenset[str] = frozenset(
    {
        "2MASS",
        "AC",
        "ACRS",
        "ACT",
        "AG",
        "AGK3",
        "AKARI",
        "APASS",
        "ATLAS2",
        "CMC14",
        "CMC15",
        "COSMOS",
        "FK4",
        "GSC",
        "GSC1.0",
        "GSC1.1",
        "GSC1.2",
        "GSC2.2",
        "GSC2.3",
        "GSCACT",
        "GZ",
        "Gaia1",
        "Gaia2",
        "Gaia3",
        "Gaia3E",
        "Gaia_2016",
        "Gaia_Int",
        "Hip1",
        "Hip2",
        "IHW",
        "IRASPSC",
        "Ida93",
        "LSST2502",
        "LickGas",
        "MPOSC3",
        "NOMAD",
        "PPM",
        "PPMXL",
        "PS1_DR1",
        "PS1_DR2",
        "Perth70",
        "SAO",
        "SAO1984",
        "SDSS16",
        "SDSS7",
        "SDSS8",
        "SDSS9",
        "SSTRC1",
        "SSTRC4",
        "Tyc1",
        "Tyc2",
        "UBAD",
        "UBSC",
        "UCAC1",
        "UCAC2",
        "UCAC3",
        "UCAC4",
        "UCAC5",
        "UNK",
        "URAT1",
        "URAT2",
        "USNOA1",
        "USNOA2",
        "USNOB1",
        "USNOB2",
        "USNOSA1",
        "USNOSA2",
        "WISE",
        "Yale",
        "ZZCAT",
    }
)

# MPC-deprecated ADES catalog codes (valid, but emit an advisory warning)
DEPRECATED_CATALOG_CODES: frozenset[str] = frozenset(
    {
        "AC",
        "ACRS",
        "ACT",
        "AGK3",
        "APASS",
        "CMC14",
        "CMC15",
        "COSMOS",
        "FK4",
        "GSC",
        "GSC1.0",
        "GSC1.1",
        "GSC1.2",
        "GSC2.2",
        "GSC2.3",
        "GSCACT",
        "GZ",
        "Hip1",
        "Hip2",
        "IHW",
        "Ida93",
        "LickGas",
        "MPOSC3",
        "PPM",
        "Perth70",
        "SAO",
        "SAO1984",
        "SDSS7",
        "SDSS8",
        "SSTRC1",
        "SSTRC4",
        "Tyc1",
        "Tyc2",
        "UCAC1",
        "UCAC2",
        "UCAC3",
        "USNOA1",
        "USNOA2",
        "USNOB1",
        "USNOB2",
        "USNOSA1",
        "USNOSA2",
        "Yale",
    }
)

# Official MPC ADES 2022 allowed magnitude band tokens
# Synced to live GET https://data.minorplanetcenter.net/api/mag-band {"band": "all"}
# (56 officially allowed=true bands, including DECam wide "VR")
VALID_BANDS: frozenset[str] = frozenset(
    {
        "Ac",
        "Ao",
        "B",
        "Bj",
        "C",
        "G",
        "Gb",
        "Gr",
        "H",
        "I",
        "IR",
        "Ic",
        "J",
        "K",
        "L",
        "Lg",
        "Li",
        "Lr",
        "Lu",
        "Lx",
        "Ly",
        "Lz",
        "Pg",
        "Pi",
        "Pr",
        "Pw",
        "Py",
        "Pz",
        "R",
        "Rc",
        "Sg",
        "Si",
        "Sr",
        "Su",
        "Sz",
        "U",
        "UNK",
        "Uj",
        "V",
        "VR",
        "Vj",
        "W",
        "W2",
        "W3",
        "W4",
        "Y",
        "c",
        "g",
        "i",
        "o",
        "r",
        "u",
        "v",
        "w",
        "y",
        "z",
    }
)

# Bands explicitly marked allowed=false in the live MPC mag-band API
DISALLOWED_BANDS: frozenset[str] = frozenset({"N", "T"})

VALID_MODES: frozenset[str] = frozenset(
    {
        "CCD",
        "CMO",
        "VID",
        "PMT",
        "PHO",
        "ENC",
        "MIC",
        "MER",
        "TDI",
        "OCC",
        "RAD",
        "UNK",
    }
)

REQUIRED_DATA_COLUMNS: frozenset[str] = frozenset(
    {"stn", "mode", "obsTime", "ra", "dec", "astCat"}
)

OBJECT_ID_COLUMNS: tuple[str, ...] = ("permID", "provID", "trkSub")

_ISO_UTC_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})T"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<frac>\d{1,9}))?Z$"
)
_STN_RE = re.compile(r"^[A-Za-z0-9]{3}$")
_INITIAL_TOKEN_RE = re.compile(r"^[A-Za-z](?:-[A-Za-z])?\.$")
_REMARKS_SNR_RE = re.compile(r"\bSNR\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", re.IGNORECASE)
_MJD_EPOCH = dt.datetime(1858, 11, 17, 0, 0, 0, tzinfo=dt.timezone.utc)


@dataclass
class LintIssue:
    """Single ADES lint finding (ERROR fails validation; WARNING is advisory)."""

    level: str  # "ERROR" or "WARNING"
    code: str
    message: str
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "line": self.line,
            "message": self.message,
        }


@dataclass
class ParsedADES:
    """Structured representation of a parsed ADES 2022 PSV document."""

    version: str | None
    headers: dict[str, list[tuple[str, str, int]]]
    columns: list[str]
    rows: list[tuple[int, dict[str, str]]]


@dataclass
class LintResult:
    """Aggregate result of Stage 0 ADES 2022 PSV validation."""

    passed: bool
    n_rows: int
    observatory_code: str | None
    submitters: list[str]
    observers: list[str]
    measurers: list[str]
    objects: list[str]
    errors: list[LintIssue] = field(default_factory=list)
    warnings: list[LintIssue] = field(default_factory=list)
    rows: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "observatory_code": self.observatory_code,
            "submitters": self.submitters,
            "observers": self.observers,
            "measurers": self.measurers,
            "objects": self.objects,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


def parse_isot_utc_to_mjd(obs_time: str) -> float:
    """Parse strict ISO-8601 UTC string ending in ``Z`` to MJD (UTC).

    Raises ``ValueError`` if ``obs_time`` does not end in ``Z`` or represents
    an invalid calendar date/time.
    """
    s = obs_time.strip()
    m = _ISO_UTC_RE.match(s)
    if not m:
        raise ValueError(
            f"obsTime {obs_time!r} must be ISO-8601 UTC ending with 'Z' "
            "(YYYY-MM-DDTHH:MM:SS[.sss]Z)"
        )
    yr = int(m.group("year"))
    mo = int(m.group("month"))
    dy = int(m.group("day"))
    hr = int(m.group("hour"))
    mn = int(m.group("minute"))
    sc = int(m.group("second"))
    frac_s = m.group("frac") or ""
    frac_sec = float(f"0.{frac_s}") if frac_s else 0.0
    base = dt.datetime(yr, mo, dy, hr, mn, sc, tzinfo=dt.timezone.utc)
    delta = base - _MJD_EPOCH
    return (delta.days * 86400.0 + delta.seconds + frac_sec) / 86400.0


def _validate_person_name(name: str, role: str, line_no: int) -> list[LintIssue]:
    """Validate single-person initialed name formatting required by MPC ADES."""
    issues: list[LintIssue] = []
    if not name:
        issues.append(
            LintIssue("ERROR", "EMPTY_NAME", f"Empty {role} name entry.", line_no)
        )
        return issues
    if any(sep in name for sep in (",", ";", "&", " and ", " et al")):
        issues.append(
            LintIssue(
                "ERROR",
                "MULTI_PERSON_NAME",
                f"{role} entry {name!r} joins multiple people; list one person per '! name' line.",
                line_no,
            )
        )
        return issues
    tokens = name.split()
    if len(tokens) < 2:
        issues.append(
            LintIssue(
                "ERROR",
                "UNINITIALED_NAME",
                f"{role} name {name!r} must include given-name initial(s) and surname (e.g. 'F. Beutler').",
                line_no,
            )
        )
        return issues
    if not _INITIAL_TOKEN_RE.match(tokens[0]):
        issues.append(
            LintIssue(
                "ERROR",
                "UNINITIALED_NAME",
                f"{role} name {name!r} is missing a leading initial with period (e.g. 'N. V. Sharma').",
                line_no,
            )
        )
    return issues


def parse_ades_text(text: str) -> ParsedADES:
    """Parse an ADES 2022 PSV string into metadata headers, columns, and rows."""
    lines = text.splitlines()
    version: str | None = None
    headers: dict[str, list[tuple[str, str, int]]] = {}
    columns: list[str] = []
    rows: list[tuple[int, dict[str, str]]] = []

    current_section: str | None = None
    in_table = False

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not in_table and raw_line.startswith("#"):
            body = raw_line[1:].strip()
            if body.startswith("version="):
                version = body.split("=", 1)[1].strip()
                current_section = None
            else:
                current_section = body
                headers.setdefault(current_section, [])
            continue
        if not in_table and raw_line.startswith("!"):
            payload = raw_line[1:].lstrip(" ")
            if " " in payload:
                key, val = payload.split(" ", 1)
                val = val.rstrip()
            else:
                key, val = payload.strip(), ""
            sec = current_section or "__orphan__"
            headers.setdefault(sec, []).append((key, val, idx))
            continue
        if "|" in raw_line:
            parts = [p.strip() for p in raw_line.split("|")]
            if not in_table:
                in_table = True
                columns = parts
            else:
                row_dict = {
                    columns[i]: (parts[i] if i < len(parts) else "")
                    for i in range(len(columns))
                }
                row_dict["__n_fields__"] = str(len(parts))
                rows.append((idx, row_dict))

    return ParsedADES(version=version, headers=headers, columns=columns, rows=rows)


def parse_ades_psv(path: str | Path) -> ParsedADES:
    """Parse an ADES 2022 PSV file from disk."""
    raw = Path(path).read_bytes().decode("utf-8")
    return parse_ades_text(raw)


def lint_ades_text(
    text: str,
    *,
    max_comment_len: int = 100,
    duplicate_epoch_tol_s: float = 1.0,
    logsnr_tol_dex: float = 0.02,
    strict_public: bool = False,
) -> LintResult:
    """Run all Stage 0 ADES 2022 PSV schema, attribution, and consistency checks."""
    errors: list[LintIssue] = []
    warnings: list[LintIssue] = []

    # 1. Line-ending hygiene: strict LF only
    if "\r" in text:
        errors.append(
            LintIssue(
                "ERROR",
                "CRLF_LINE_ENDINGS",
                "File contains CR/CRLF line endings; MPC ADES PSV requires LF ('\\n') line endings.",
                1,
            )
        )

    raw_lines = text.split("\n")
    if not raw_lines or raw_lines[0].strip() != "# version=2022":
        errors.append(
            LintIssue(
                "ERROR",
                "BAD_VERSION_HEADER",
                f"Line 1 must be '# version=2022' (found {raw_lines[0]!r}).",
                1,
            )
        )

    parsed = parse_ades_text(text)

    # 2. Metadata blocks & attribution separation
    obs_entries = parsed.headers.get("observatory", [])
    obs_code: str | None = None
    for k, v, ln in obs_entries:
        if k == "mpcCode":
            obs_code = v.strip()
            if not _STN_RE.match(obs_code):
                errors.append(
                    LintIssue(
                        "ERROR",
                        "INVALID_MPC_CODE",
                        f"Header '! mpcCode {obs_code}' is not a valid 3-character MPC station code.",
                        ln,
                    )
                )
    if obs_code is None:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_OBSERVATORY",
                "Missing '# observatory' section with '! mpcCode <STN>'.",
            )
        )

    submitters: list[str] = []
    for k, v, ln in parsed.headers.get("submitter", []):
        if k == "name":
            name = v.strip()
            submitters.append(name)
            errors.extend(_validate_person_name(name, "submitter", ln))
    if not submitters:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_SUBMITTER",
                "Missing '# submitter' section with '! name <Initials Surname>'.",
            )
        )

    measurers: list[str] = []
    for k, v, ln in parsed.headers.get("measurers", []):
        if k == "name":
            name = v.strip()
            measurers.append(name)
            errors.extend(_validate_person_name(name, "measurer", ln))
    if not measurers:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_MEASURERS",
                "Missing '# measurers' section separating archival measurer from original observers.",
            )
        )

    observers: list[str] = []
    seen_obs: dict[str, int] = {}
    for k, v, ln in parsed.headers.get("observers", []):
        if k == "name":
            name = v.strip()
            observers.append(name)
            errors.extend(_validate_person_name(name, "observer", ln))
            norm = re.sub(r"\s+", " ", name).lower()
            if norm in seen_obs:
                errors.append(
                    LintIssue(
                        "ERROR",
                        "DUPLICATE_OBSERVER",
                        f"Duplicate observer {name!r} (first listed on line {seen_obs[norm]}).",
                        ln,
                    )
                )
            else:
                seen_obs[norm] = ln
    if not observers:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_OBSERVERS",
                "Missing '# observers' section listing original archive/exposure observers.",
            )
        )

    # Check archival attribution separation: warn if measurer is also listed as sole observer
    if observers and measurers and set(observers) == set(measurers):
        warnings.append(
            LintIssue(
                "WARNING",
                "ATTRIBUTION_OVERLAP",
                "Observers list is identical to measurers list; for archival precovery, "
                "'# observers' should credit original exposure observers and '# measurers' "
                "the archival measurer.",
            )
        )

    # 3. Comment line length <= 100 chars
    for k, v, ln in parsed.headers.get("comment", []):
        if k == "line" and len(v) > max_comment_len:
            errors.append(
                LintIssue(
                    "ERROR",
                    "COMMENT_TOO_LONG",
                    f"Comment line length is {len(v)} chars (MPC ADES limit is <= {max_comment_len}).",
                    ln,
                )
            )

    # Optional strict public hygiene (no personal contacts/emails)
    if strict_public and "contacts" in parsed.headers:
        errors.append(
            LintIssue(
                "ERROR",
                "PUBLIC_CONTACTS_HEADER",
                "'# contacts' block present under strict_public mode; omit personal contact details in public repos.",
            )
        )

    # 4. Data table columns
    if not parsed.columns:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_DATA_TABLE",
                "No pipe-separated ('|') ADES data header or observation rows found.",
            )
        )
        return LintResult(
            passed=False,
            n_rows=0,
            observatory_code=obs_code,
            submitters=submitters,
            observers=observers,
            measurers=measurers,
            objects=[],
            errors=errors,
            warnings=warnings,
            rows=[],
        )

    col_set = set(parsed.columns)
    missing_cols = sorted(REQUIRED_DATA_COLUMNS - col_set)
    if missing_cols:
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_COLUMNS",
                f"Missing required ADES columns: {', '.join(missing_cols)}.",
            )
        )
    if not any(c in col_set for c in OBJECT_ID_COLUMNS):
        errors.append(
            LintIssue(
                "ERROR",
                "MISSING_OBJECT_ID_COLUMN",
                "ADES table must include at least one object identifier column: permID, provID, or trkSub.",
            )
        )

    if not parsed.rows:
        errors.append(
            LintIssue("ERROR", "NO_OBSERVATION_ROWS", "ADES data table contains 0 observation rows.")
        )

    # 5. Per-row validation
    clean_rows: list[dict[str, str]] = []
    seen_objects: list[str] = []
    epochs_by_obj_stn: dict[tuple[str, str], list[tuple[float, int, str]]] = {}

    for ln, raw_row in parsed.rows:
        n_fields = int(raw_row.get("__n_fields__", str(len(parsed.columns))))
        row = {k: v for k, v in raw_row.items() if k != "__n_fields__"}
        clean_rows.append(row)

        if n_fields != len(parsed.columns):
            errors.append(
                LintIssue(
                    "ERROR",
                    "COLUMN_COUNT_MISMATCH",
                    f"Row has {n_fields} pipe-separated fields, expected {len(parsed.columns)}.",
                    ln,
                )
            )
            continue

        # Object ID
        obj_id = (
            row.get("permID", "").strip()
            or row.get("provID", "").strip()
            or row.get("trkSub", "").strip()
        )
        if not obj_id:
            errors.append(
                LintIssue(
                    "ERROR",
                    "MISSING_OBJECT_ID",
                    "Observation row has empty permID, provID, and trkSub.",
                    ln,
                )
            )
        elif obj_id not in seen_objects:
            seen_objects.append(obj_id)

        # Station code
        stn = row.get("stn", "").strip()
        if not _STN_RE.match(stn):
            errors.append(
                LintIssue(
                    "ERROR",
                    "INVALID_STN",
                    f"Invalid station code {stn!r}; expected 3-character MPC code.",
                    ln,
                )
            )
        elif obs_code and stn != obs_code:
            warnings.append(
                LintIssue(
                    "WARNING",
                    "STN_HEADER_MISMATCH",
                    f"Row stn {stn!r} differs from '# observatory' mpcCode {obs_code!r}.",
                    ln,
                )
            )

        # Mode
        mode = row.get("mode", "").strip()
        if mode not in VALID_MODES:
            errors.append(
                LintIssue(
                    "ERROR",
                    "INVALID_MODE",
                    f"Invalid ADES mode {mode!r} (valid examples: CCD, CMO, TDI).",
                    ln,
                )
            )

        # obsTime (strict UTC with trailing Z) + duplicate epoch check
        obs_time = row.get("obsTime", "").strip()
        mjd: float | None = None
        try:
            mjd = parse_isot_utc_to_mjd(obs_time)
        except ValueError as exc:
            errors.append(LintIssue("ERROR", "INVALID_OBSTIME", str(exc), ln))

        if mjd is not None and obj_id and stn:
            key = (obj_id, stn)
            prev_list = epochs_by_obj_stn.setdefault(key, [])
            for prev_mjd, prev_ln, prev_str in prev_list:
                if abs(mjd - prev_mjd) * 86400.0 <= duplicate_epoch_tol_s:
                    errors.append(
                        LintIssue(
                            "ERROR",
                            "DUPLICATE_EPOCH",
                            f"Duplicate/near-duplicate epoch {obs_time!r} for ({obj_id}, {stn}) "
                            f"within {duplicate_epoch_tol_s:.1f}s of line {prev_ln} ({prev_str!r}).",
                            ln,
                        )
                    )
                    break
            if prev_list and mjd < prev_list[-1][0] - (duplicate_epoch_tol_s / 86400.0):
                warnings.append(
                    LintIssue(
                        "WARNING",
                        "NON_CHRONOLOGICAL",
                        f"Observation {obs_time!r} is earlier than previous row {prev_list[-1][2]!r} for {obj_id}.",
                        ln,
                    )
                )
            prev_list.append((mjd, ln, obs_time))

        # Coordinates
        try:
            ra = float(row.get("ra", ""))
            if not (0.0 <= ra < 360.0) or not math.isfinite(ra):
                errors.append(
                    LintIssue("ERROR", "INVALID_RA", f"RA {ra} out of range [0, 360).", ln)
                )
        except ValueError:
            errors.append(
                LintIssue("ERROR", "INVALID_RA", f"Non-numeric RA {row.get('ra', '')!r}.", ln)
            )

        try:
            dec = float(row.get("dec", ""))
            if not (-90.0 <= dec <= 90.0) or not math.isfinite(dec):
                errors.append(
                    LintIssue("ERROR", "INVALID_DEC", f"Dec {dec} out of range [-90, +90].", ln)
                )
        except ValueError:
            errors.append(
                LintIssue("ERROR", "INVALID_DEC", f"Non-numeric Dec {row.get('dec', '')!r}.", ln)
            )

        # Astrometric uncertainties
        for ucol in ("rmsRA", "rmsDec"):
            if ucol in row and row[ucol] != "":
                try:
                    uval = float(row[ucol])
                    if not (math.isfinite(uval) and uval > 0.0):
                        errors.append(
                            LintIssue(
                                "ERROR",
                                "INVALID_RMS",
                                f"{ucol} must be positive finite (got {row[ucol]!r}).",
                                ln,
                            )
                        )
                except ValueError:
                    errors.append(
                        LintIssue(
                            "ERROR",
                            "INVALID_RMS",
                            f"Non-numeric {ucol} {row[ucol]!r}.",
                            ln,
                        )
                    )

        # astCat
        ast_cat = row.get("astCat", "").strip()
        if ast_cat not in VALID_CATALOG_CODES:
            hint = ""
            if ast_cat.upper() == "LSDR10":
                hint = " ('LSDR10' is not a valid MPC ADES catalogue; calibrate to 'Gaia3' or use 'UNK')"
            errors.append(
                LintIssue(
                    "ERROR",
                    "INVALID_ASTCAT",
                    f"Invalid MPC ADES astCat token {ast_cat!r}.{hint}",
                    ln,
                )
            )
        elif ast_cat in DEPRECATED_CATALOG_CODES:
            warnings.append(
                LintIssue(
                    "WARNING",
                    "DEPRECATED_ASTCAT",
                    f"astCat token {ast_cat!r} is marked deprecated by the MPC catalog-codes API.",
                    ln,
                )
            )

        # Photometry: mag, band, photCat
        mag_s = row.get("mag", "").strip()
        band_s = row.get("band", "").strip()
        phot_cat = row.get("photCat", "").strip()

        if mag_s:
            try:
                mag_v = float(mag_s)
                if not (math.isfinite(mag_v) and -5.0 <= mag_v <= 35.0):
                    errors.append(
                        LintIssue("ERROR", "INVALID_MAG", f"Magnitude {mag_v} out of range.", ln)
                    )
            except ValueError:
                errors.append(
                    LintIssue("ERROR", "INVALID_MAG", f"Non-numeric mag {mag_s!r}.", ln)
                )
            if not band_s:
                errors.append(
                    LintIssue("ERROR", "MISSING_BAND", "mag is provided but band is empty.", ln)
                )
            if "photCat" in row and not phot_cat:
                errors.append(
                    LintIssue(
                        "ERROR",
                        "MISSING_PHOTCAT",
                        "mag is provided but photCat is empty.",
                        ln,
                    )
                )

        if band_s and band_s not in VALID_BANDS:
            hint = ""
            if band_s in DISALLOWED_BANDS:
                hint = f" ({band_s!r} is explicitly disallowed by the MPC mag-band API for ADES submissions)"
            errors.append(
                LintIssue(
                    "ERROR",
                    "INVALID_BAND",
                    f"Invalid MPC ADES band token {band_s!r}.{hint}",
                    ln,
                )
            )

        if phot_cat and phot_cat not in VALID_CATALOG_CODES:
            hint = ""
            if phot_cat.upper() == "LSDR10":
                hint = " ('LSDR10' is not a valid MPC ADES catalogue; calibrate to 'Gaia3' or use 'UNK')"
            errors.append(
                LintIssue(
                    "ERROR",
                    "INVALID_PHOTCAT",
                    f"Invalid MPC ADES photCat token {phot_cat!r}.{hint}",
                    ln,
                )
            )
        elif phot_cat in DEPRECATED_CATALOG_CODES:
            warnings.append(
                LintIssue(
                    "WARNING",
                    "DEPRECATED_PHOTCAT",
                    f"photCat token {phot_cat!r} is marked deprecated by the MPC catalog-codes API.",
                    ln,
                )
            )

        # logSNR consistency check
        logsnr_s = row.get("logSNR", "").strip()
        remarks_s = row.get("remarks", "").strip()
        if logsnr_s:
            try:
                logsnr_v = float(logsnr_s)
                if not (math.isfinite(logsnr_v) and 0.0 < logsnr_v <= 6.0):
                    errors.append(
                        LintIssue(
                            "ERROR",
                            "INVALID_LOGSNR",
                            f"logSNR {logsnr_v} outside valid log10(SNR) range (0, 6].",
                            ln,
                        )
                    )
                else:
                    if logsnr_v < math.log10(3.0):
                        warnings.append(
                            LintIssue(
                                "WARNING",
                                "LOW_SNR",
                                f"logSNR={logsnr_v:.3f} corresponds to SNR={10.0**logsnr_v:.2f} (< 3.0).",
                                ln,
                            )
                        )
                    m_snr = _REMARKS_SNR_RE.search(remarks_s)
                    if m_snr:
                        snr_rem = float(m_snr.group(1))
                        if snr_rem > 0.0:
                            expected_logsnr = math.log10(snr_rem)
                            if abs(logsnr_v - expected_logsnr) > logsnr_tol_dex:
                                errors.append(
                                    LintIssue(
                                        "ERROR",
                                        "LOGSNR_MISMATCH",
                                        f"logSNR={logsnr_v:.3f} disagrees with remarks SNR={snr_rem:.2f} "
                                        f"(expected log10(SNR)={expected_logsnr:.3f}; check for ln vs log10).",
                                        ln,
                                    )
                                )
            except ValueError:
                errors.append(
                    LintIssue(
                        "ERROR",
                        "INVALID_LOGSNR",
                        f"Non-numeric logSNR {logsnr_s!r}.",
                        ln,
                    )
                )

    return LintResult(
        passed=len(errors) == 0,
        n_rows=len(clean_rows),
        observatory_code=obs_code,
        submitters=submitters,
        observers=observers,
        measurers=measurers,
        objects=seen_objects,
        errors=errors,
        warnings=warnings,
        rows=clean_rows,
    )


def lint_ades_psv(
    path: str | Path,
    *,
    max_comment_len: int = 100,
    duplicate_epoch_tol_s: float = 1.0,
    logsnr_tol_dex: float = 0.02,
    strict_public: bool = False,
) -> LintResult:
    """Read and lint an ADES 2022 PSV file from disk."""
    raw = Path(path).read_bytes().decode("utf-8")
    return lint_ades_text(
        raw,
        max_comment_len=max_comment_len,
        duplicate_epoch_tol_s=duplicate_epoch_tol_s,
        logsnr_tol_dex=logsnr_tol_dex,
        strict_public=strict_public,
    )
