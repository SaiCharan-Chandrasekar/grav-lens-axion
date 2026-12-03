"""
paths.py  (gravlensax)
==============================

Every folder of the package in one place. All scripts read and write through these names, so
the code runs from any working directory and the folder layout is defined only here:

    code/common/        shared modules, quantization test, survey and population analyses
    code/B1152+199/     doubly imaged system
    code/B1608+656/     quadruply imaged system
    caches/<group>/     machine-readable intermediate products (JSON, NPZ, pickled plot inputs)
    reports/<group>/    headline results (results_*.json) and the logs of the final runs
    plots/main_figures/                     figures of the Letter
    plots/supplemental_figures/<group>/     figures of the Supplemental Material

USAGE
    from paths import CACHE_B1608, SUPP_B1608      (code/common must be on sys.path; the modules of
                                                    code/B1152+199 and code/B1608+656 put it there
                                                    through their _unified_path.py)
REQUIREMENTS
    Python standard library only. No runtime cost.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CODE_COMMON = os.path.join(ROOT, "code", "common")
CODE_B1152 = os.path.join(ROOT, "code", "B1152+199")
CODE_B1608 = os.path.join(ROOT, "code", "B1608+656")

CACHE_COMMON = os.path.join(ROOT, "caches", "common")
CACHE_B1152 = os.path.join(ROOT, "caches", "B1152+199")
CACHE_B1608 = os.path.join(ROOT, "caches", "B1608+656")
CACHE_B1608_2DEF = os.path.join(CACHE_B1608, "cache_2def")     # two-deflector lens model (adopted)
INPUTS = os.path.join(CACHE_COMMON, "inputs")                  # data exported between the analyses

REPORTS_COMMON = os.path.join(ROOT, "reports", "common")
REPORTS_B1152 = os.path.join(ROOT, "reports", "B1152+199")
REPORTS_B1608 = os.path.join(ROOT, "reports", "B1608+656")

MAIN_FIGURES = os.path.join(ROOT, "plots", "main_figures")
SUPP_COMMON = os.path.join(ROOT, "plots", "supplemental_figures", "common")
SUPP_B1152 = os.path.join(ROOT, "plots", "supplemental_figures", "B1152+199")
SUPP_B1608 = os.path.join(ROOT, "plots", "supplemental_figures", "B1608+656")


def b1608_cache(name="cache"):
    """Cache folder of the quad analysis from a command-line value: "cache" (the default) is
    caches/B1608+656, "cache_2def" its two-deflector sub-folder; an absolute path is kept."""
    if os.path.isabs(name):
        return name
    return CACHE_B1608 if name in ("", ".", "cache") else os.path.join(CACHE_B1608, name)
