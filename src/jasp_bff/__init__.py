"""JASP Bayes Factor Functions (NEO) module in pure Python + SciPy."""

from importlib.resources import files
from pathlib import Path

import jasp

from .analyses import (
    BFFANOVAOptions,
    BFFChi2Options,
    BFFIndependentSamplesTTestOptions,
    BFFIndependentSamplesZTestOptions,
    BFFOneSampleTTestOptions,
    BFFOneSampleZTestOptions,
    bff_anova,
    bff_chi2,
    bff_independent_samples_t_test,
    bff_independent_samples_z_test,
    bff_one_sample_t_test,
    bff_one_sample_z_test,
)
from .engine import (
    BFFResult,
    chi2_test_bff,
    dnlnm,
    f_test_bff,
    t_test_bff,
    z_test_bff,
)

_UI_DIR = Path(str(files("jasp_bff") / "jaspBFFNeo"))

MODULE = jasp.JaspModule(
    name="jaspBFFNeo",
    version="0.1.0",
    analyses={
        "bffOneSampleZTest": bff_one_sample_z_test,
        "bffIndependentSamplesZTest": bff_independent_samples_z_test,
        "bffOneSampleTTest": bff_one_sample_t_test,
        "bffIndependentSamplesTTest": bff_independent_samples_t_test,
        "bffANOVA": bff_anova,
        "bffChi2": bff_chi2,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "BFFANOVAOptions",
    "BFFChi2Options",
    "BFFIndependentSamplesTTestOptions",
    "BFFIndependentSamplesZTestOptions",
    "BFFOneSampleTTestOptions",
    "BFFOneSampleZTestOptions",
    "BFFResult",
    "MODULE",
    "bff_anova",
    "bff_chi2",
    "bff_independent_samples_t_test",
    "bff_independent_samples_z_test",
    "bff_one_sample_t_test",
    "bff_one_sample_z_test",
    "chi2_test_bff",
    "dnlnm",
    "f_test_bff",
    "t_test_bff",
    "z_test_bff",
]
