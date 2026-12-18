"""Command-line interface for ``archival-ades-verifier`` (``ades-archcheck``).

Subcommands:
  - ``ades-archcheck lint <psv> [...]``: Stage 0 ADES 2022 schema & attribution linter.
  - ``ades-archcheck verify-orbit <bundle.json>``: Stage 2/3 pure-stdlib 10-body
    barycentric (``MU_SSB``) orbit fit & cold-start LOOpO verifier.
  - ``ades-archcheck report <psv> [--orbit <bundle.json>]``: Unified MPC Stage 0-3
    validation report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .ades_lint import LintResult, lint_ades_psv
from .stage2_orbit import verify_orbit_bundle


def _format_lint_human(path: Path, res: LintResult) -> str:
    status = "PASS" if res.passed else "FAIL"
    lines = [
        f"[{status}] Stage 0 ADES 2022 Lint: {path}",
        f"  Observatory : {res.observatory_code or 'MISSING'} | Rows: {res.n_rows} | Objects: {', '.join(res.objects) or 'NONE'}",
        f"  Submitter   : {', '.join(res.submitters) or 'MISSING'}",
        f"  Measurers   : {', '.join(res.measurers) or 'MISSING'}",
        f"  Observers   : {len(res.observers)} ({', '.join(res.observers[:6])}{'...' if len(res.observers) > 6 else ''})",
        f"  Diagnostics : {len(res.errors)} error(s), {len(res.warnings)} warning(s)",
    ]
    for issue in res.errors:
        loc = f"line {issue.line}" if issue.line is not None else "header"
        lines.append(f"    [ERROR] ({issue.code}, {loc}): {issue.message}")
    for issue in res.warnings:
        loc = f"line {issue.line}" if issue.line is not None else "header"
        lines.append(f"    [WARN ] ({issue.code}, {loc}): {issue.message}")
    return "\n".join(lines)


def _format_orbit_human(res: dict[str, Any]) -> str:
    status = "PASS" if res["passed"] else "FAIL"
    fit = res["fit"]
    el = fit["elements_bary"]
    lines = [
        f"[{status}] Stage 2/3 10-Body Barycentric Orbit Verification: {res['designation']}",
        f"  Astrometry  : n={fit['n_obs']} obs | arc={fit['arc_years']:.3f} yr ({fit['arc_days']:.1f} d)",
        f"  Residuals   : RMS_1D={fit['rms_1d_as']:.4f}\" | RMS_2D={fit['rms_2d_as']:.4f}\" | "
        f"Max_2D={fit['max_2d_as']:.4f}\" | chi2/dof={fit['chi2_dof']:.3f} (dof={fit['dof']})",
        f"  Bary (MU_SSB): a={el['a']:.5f} AU | e={el['e']:.5f} | q={el['q']:.5f} AU | "
        f"Q={el['Q']:.3f} AU | i={el['i']:.4f} deg | P={el['period_yr']:.2f} yr",
        f"  Checks      : " + ", ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in res["checks"].items()),
    ]
    if res["loopo_holdouts"]:
        lines.append("  Cold-Start LOOpO Holdouts:")
        for h in res["loopo_holdouts"]:
            lines.append(
                f"    - hold {h['held_opposition']:18s}: n_train={h['n_train']:2d}, n_held={h['n_held']:2d} | "
                f"med_miss={h['med_blind_miss_as']:.4f}\", max_miss={h['max_blind_miss_as']:.4f}\""
            )
    return "\n".join(lines)


def _cmd_lint(args: argparse.Namespace) -> int:
    all_ok = True
    json_payload: list[dict[str, Any]] = []
    for p_str in args.psv:
        path = Path(p_str)
        if not path.is_file():
            all_ok = False
            if args.json:
                json_payload.append(
                    {
                        "file": str(path),
                        "passed": False,
                        "n_rows": 0,
                        "n_errors": 1,
                        "n_warnings": 0,
                        "errors": [
                            {
                                "level": "ERROR",
                                "code": "FILE_NOT_FOUND",
                                "line": None,
                                "message": f"File not found: {path}",
                            }
                        ],
                        "warnings": [],
                    }
                )
            else:
                print(f"[FAIL] File not found: {path}", file=sys.stderr)
            continue
        res = lint_ades_psv(
            path,
            max_comment_len=args.max_comment_len,
            strict_public=args.strict_public,
        )
        all_ok = all_ok and res.passed
        if args.json:
            entry = res.to_dict()
            entry["file"] = str(path)
            json_payload.append(entry)
        else:
            print(_format_lint_human(path, res))
    if args.json:
        if len(json_payload) == 1:
            print(json.dumps(json_payload[0], indent=2))
        else:
            print(json.dumps(json_payload, indent=2))
    return 0 if all_ok else 1


def _cmd_verify_orbit(args: argparse.Namespace) -> int:
    path = Path(args.bundle)
    if not path.is_file():
        print(f"[FAIL] Orbit bundle not found: {path}", file=sys.stderr)
        return 1
    res = verify_orbit_bundle(
        path,
        max_rms_1d_as=args.max_rms,
        max_chi2_dof=args.max_chi2_dof,
        max_loopo_miss_as=args.max_loopo_miss,
        run_loopo=not args.no_loopo,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(_format_orbit_human(res))
    return 0 if res["passed"] else 1


def _cmd_report(args: argparse.Namespace) -> int:
    psv_path = Path(args.psv)
    if not psv_path.is_file():
        print(f"[FAIL] PSV file not found: {psv_path}", file=sys.stderr)
        return 1

    lint_res = lint_ades_psv(psv_path, strict_public=args.strict_public)
    orbit_res: dict[str, Any] | None = None
    if args.orbit:
        orbit_path = Path(args.orbit)
        if not orbit_path.is_file():
            print(f"[FAIL] Orbit bundle not found: {orbit_path}", file=sys.stderr)
            return 1
        orbit_res = verify_orbit_bundle(orbit_path, run_loopo=not args.no_loopo)

    overall_pass = lint_res.passed and (orbit_res["passed"] if orbit_res is not None else True)
    report_obj: dict[str, Any] = {
        "tool": f"archival-ades-verifier {__version__}",
        "psv_file": str(psv_path),
        "overall_passed": overall_pass,
        "stage0_ades_lint": lint_res.to_dict(),
        "stage1_fits_notes": (
            "Pixel/WCS/PSF/cross-band checks available via archcheck.stage1_fits "
            "(install optional [fits] extra for local FITS cutouts)."
        ),
        "stage2_3_orbit": orbit_res,
    }

    if args.json:
        print(json.dumps(report_obj, indent=2))
    else:
        print("=" * 72)
        print(f"ARCHIVAL ADES PRE-SUBMISSION VALIDATION REPORT (v{__version__})")
        print("=" * 72)
        print(_format_lint_human(psv_path, lint_res))
        print("-" * 72)
        print("Stage 0 Observation Table Summary:")
        for idx, row in enumerate(lint_res.rows, start=1):
            obj = row.get("provID") or row.get("permID") or row.get("trkSub") or "?"
            mag_s = f"{row.get('mag', '')} {row.get('band', '')}".strip() or "-"
            print(
                f"  {idx:2d}. {obj:11s} | {row.get('stn', '?'):3s} | {row.get('obsTime', ''):24s} | "
                f"RA={row.get('ra', ''):>11s} Dec={row.get('dec', ''):>11s} | mag={mag_s:8s} | {row.get('astCat', '')}"
            )
        if orbit_res is not None:
            print("-" * 72)
            print(_format_orbit_human(orbit_res))
        print("=" * 72)
        print(f"OVERALL VERDICT: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ades-archcheck",
        description="IAU MPC Stage 0-3 Archival Observation Validation Tool (archcheck).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lint = sub.add_parser("lint", help="Run Stage 0 ADES 2022 schema, attribution & hygiene linter.")
    p_lint.add_argument("psv", nargs="+", help="Path(s) to ADES 2022 .psv file(s).")
    p_lint.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_lint.add_argument("--strict-public", action="store_true", help="Reject '# contacts' headers for public repos.")
    p_lint.add_argument("--max-comment-len", type=int, default=100, help="Maximum '# comment' line length (default: 100).")
    p_lint.set_defaults(func=_cmd_lint)

    p_orb = sub.add_parser(
        "verify-orbit",
        help="Run Stage 2/3 pure-stdlib 10-body barycentric (MU_SSB) orbit & cold-start LOOpO check.",
    )
    p_orb.add_argument("bundle", help="Path to observation bundle JSON.")
    p_orb.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_orb.add_argument("--no-loopo", action="store_true", help="Skip Leave-One-Opposition-Out holdouts.")
    p_orb.add_argument("--max-rms", type=float, default=0.50, help="Max allowed 1D RMS [arcsec] (default: 0.50).")
    p_orb.add_argument("--max-chi2-dof", type=float, default=5.0, help="Max allowed reduced chi2 (default: 5.0).")
    p_orb.add_argument("--max-loopo-miss", type=float, default=5.0, help="Max allowed LOOpO blind miss [arcsec] (default: 5.0).")
    p_orb.set_defaults(func=_cmd_verify_orbit)

    p_rep = sub.add_parser("report", help="Generate unified Stage 0-3 archival validation report.")
    p_rep.add_argument("psv", help="Path to ADES 2022 .psv file.")
    p_rep.add_argument("--orbit", help="Optional observation bundle JSON for Stage 2/3 orbit & LOOpO verification.")
    p_rep.add_argument("--no-loopo", action="store_true", help="Skip LOOpO holdouts when --orbit is provided.")
    p_rep.add_argument("--strict-public", action="store_true", help="Reject '# contacts' headers.")
    p_rep.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
