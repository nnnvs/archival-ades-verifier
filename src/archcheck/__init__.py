"""archcheck: Reproducible IAU MPC Stage 0-3 archival ADES 2022 verifier.

Core Stage 0 (ADES 2022 linting) and Stage 2/3 (10-body barycentric orbit
verification and cold-start LOOpO testing) run purely on the Python standard
library with zero network access. Optional Stage 1 FITS pixel/WCS/PSF/reference
checks use ``numpy``, ``astropy``, and ``scipy`` via ``pip install .[fits]``.
"""

from .ades_lint import LintResult, lint_ades_psv, lint_ades_text, parse_ades_psv
from .stage2_orbit import (
    MU_SSB,
    MU_SUN,
    OrbitFitResult,
    fit_orbit_10body,
    kepler_to_bary_state,
    predict_radec_10body,
    run_cold_start_loopo,
    state_to_bary_kepler,
    verify_orbit_bundle,
)

__all__ = [
    "__version__",
    "LintResult",
    "lint_ades_psv",
    "lint_ades_text",
    "parse_ades_psv",
    "MU_SUN",
    "MU_SSB",
    "OrbitFitResult",
    "fit_orbit_10body",
    "kepler_to_bary_state",
    "predict_radec_10body",
    "run_cold_start_loopo",
    "state_to_bary_kepler",
    "verify_orbit_bundle",
]

__version__ = "0.1.0"
