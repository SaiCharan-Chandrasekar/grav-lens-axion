"""
string_probability.py
=====================

Two corrections to the earlier analysis, both forced by the published papers.

CORRECTION 1: THE STRING-CROSSING PROBABILITY WAS NEVER PROPERLY INCLUDED
------------------------------------------------------------------------
Earlier stages of this pipeline used p_hit ~ 1e-6 per lens as an unsourced guess. The
correct expression is Agrawal, Hook & Huang (arXiv:1912.02823v2) Eq. (6.2). Their setup:
the two photon trajectories of a doubly imaged quasar form a CLOSED CURVE, enclosing

    A_enc  ~=  D_L D_S beta / 2                                          (their Eq. 6.1)

where beta is the image separation. If an axion string pierces that area, the two images
acquire a relative, quantized polarization rotation. The probability is

    p  ~=  xi A_enc H_0^2  ~=  1e-3 (xi/100) (beta/10'')                 (their Eq. 6.2)

with beta in ARCSECONDS, normalized to 10 arcsec, and xi the number of long strings per
Hubble volume (the string network density parameter).
Source: arXiv:1912.02823v2, page 24 (page 25 of the PDF), Eq. (6.2), read from the page
image. The PDF text layer renders the double-prime of 10'' as "00", producing "1000"; the
same happens to "20''" three lines above it ("2000"). An earlier revision of this module read
the normalization as 1000 milliarcseconds (= 1 arcsec), which overstated p by exactly 10.
CORRECTED in this revision.

For CLASS B1152+199, beta = 1.56 arcsec:

    p = 1.56e-4 (xi/100)   ->   1.6e-6 (xi=1), 1.6e-5 (xi=10), 1.6e-4 (xi=100).

CROSS-CHECK. The first equality of Eq. (6.2), evaluated directly with this system's own
Planck18 distances, gives p = xi A_enc H_0^2 = 4.0e-5 (xi/100): a factor ~3.9 below the
scaling form, because the scaling form's normalization corresponds to D_L D_S H_0^2/c^2
~ 0.41, larger than B1152's 0.10. The scaling form of Eq. (6.2) is used as fiducial, as
quoted by AHH; p_direct() is provided so the more pessimistic value can be propagated.

With p << 1, a null result on ONE system
excludes essentially nothing, because the experiment almost certainly had no string to
detect. Any quoted E/N limit is CONDITIONAL on a string having crossed.

CORRECTION 2: E/N MODEL WINDOWS  [VERIFIED AT SOURCE]
-----------------------------------------------------
Source: Agrawal, Fan, Reece & Wang, "Experimental Targets for Photon Couplings of the QCD
Axion", arXiv:1709.06085v2 (JHEP). Their Eq. (1.5) writes the UV contribution as

    g_a_gamma^UV = r alpha_EM / (2 pi f_a),      r = E/N,

and the text states that with special representations of KSVZ fermions, or multiple
Higgses (9 Higgses) with particular PQ charges in DFSZ, and requiring the Standard Model
Landau poles to sit above the Planck scale, the coupling can be maximally enhanced to

    KSVZ maximal   E/N = 170/3 ~= 56.67
    DFSZ maximal   E/N = 524/3 ~= 174.67

confirming the values used here. The standard benchmarks E/N = 0 (KSVZ) and E/N = 8/3
(DFSZ) are the textbook values; that same paper notes E/N = 2 as a tuned case in which the
coupling is suppressed by a factor ~20 through cancellation against the IR term.

A REFINEMENT THIS SOURCE FORCES. Their Eq. (1.4) gives an additional IR contribution from
axion-meson mixing,

    g_a_gamma^IR = -1.92(4) alpha_EM / (2 pi f_a),

so for a genuine QCD axion the coefficient entering the photon coupling is

    C = E/N - 1.92,     not E/N.

For the topological rotation this propagates directly, since
Delta_chi = (1/2) g_a_gamma * Delta_a  with  Delta_a = n * 2 pi f_a, giving

    Delta_chi = n (alpha_EM / 2) C.

The IR term arises from mixing with QCD mesons and therefore requires a gluon coupling. The
target of THIS project is an ultralight axion-LIKE particle string (the QCD axion is
excluded here because its mass confines the field winding to a sub-millimetre wall
thickness, so photon paths at kpc-Gpc scales see no field difference). For a generic ALP
with no gluon coupling there is no meson mixing and C = E/N. Both conventions are therefore
implemented below, with ALP (C = E/N) as the default and the QCD case available via
`use_qcd_ir_term=True`, so the distinction is explicit rather than buried.

Packages: numpy, pandas, astropy.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from b1152_data import GEOMETRY, CHI_QUANTUM_DEG

import _unified_path                                    # noqa: F401
import unified_constants as UC
from unified_constants import (ARCSEC_TO_RAD, string_crossing_probability,
                               a_max_ambient, en_max_ambient)


# =======================================================================================
# E/N model windows
# =======================================================================================

# IR contribution from axion-meson mixing, AFRW Eq. (1.4). Applies to the QCD axion only.
QCD_IR_COEFFICIENT = 1.92

MODEL_WINDOWS: Dict[str, Dict[str, float]] = {
    "KSVZ": {"standard": 0.0, "max": 170.0 / 3.0},
    "DFSZ": {"standard": 8.0 / 3.0, "max": 524.0 / 3.0},
}


def effective_coefficient(en: float, use_qcd_ir_term: bool = False) -> float:
    """
    C entering Delta_chi = n (alpha_EM/2) C.

    ALP (default):  C = E/N          -- no gluon coupling, so no meson mixing.
    QCD axion:      C = E/N - 1.92   -- AFRW Eqs. (1.4)+(1.5).
    """
    return en - QCD_IR_COEFFICIENT if use_qcd_ir_term else en


BENCHMARKS: Dict[str, float] = {
    "KSVZ standard (E/N = 0)": 0.0,
    "DFSZ standard (E/N = 8/3)": 8.0 / 3.0,
    "KSVZ maximal (E/N = 170/3)": 170.0 / 3.0,
    "DFSZ maximal (E/N = 524/3)": 524.0 / 3.0,
}


def anomaly_from_angle(delta_theta_deg: float, winding_number: int = 1,
                       use_qcd_ir_term: bool = False) -> float:
    """Delta_chi_topo = n (alpha_EM/2) C  =>  C = Delta_theta / (n alpha_EM/2)."""
    c = delta_theta_deg / (winding_number * CHI_QUANTUM_DEG)
    return c + QCD_IR_COEFFICIENT if use_qcd_ir_term else c


def angle_from_anomaly(anomaly: float, winding_number: int = 1,
                       use_qcd_ir_term: bool = False) -> float:
    return winding_number * CHI_QUANTUM_DEG * effective_coefficient(anomaly, use_qcd_ir_term)


# =======================================================================================
# AHH Eq. (6.2)
# =======================================================================================

def p_direct(separation_arcsec: float, xi: float = 100.0) -> float:
    """First equality of AHH Eq. (6.2), p = xi A_enc H_0^2, with this system's distances in the
    unified cosmology. About 3.9x below the scaling form for B1152+199."""
    return UC.p_direct(separation_arcsec, GEOMETRY.z_gal, GEOMETRY.z_qso, xi)


def enclosed_area_mpc2(separation_arcsec: float,
                       d_l_mpc: Optional[float] = None,
                       d_s_mpc: Optional[float] = None) -> float:
    """AHH Eq. (6.1): A_enc ~= D_L D_S beta / 2, with beta in radians."""
    if d_l_mpc is None or d_s_mpc is None:
        return UC.enclosed_area_mpc2(separation_arcsec, GEOMETRY.z_gal, GEOMETRY.z_qso)
    return d_l_mpc * d_s_mpc * separation_arcsec * ARCSEC_TO_RAD / 2.0


def probability_table(separation_arcsec: float = None,
                      xi_grid=(1.0, 10.0, 100.0)) -> List[Dict]:
    sep = GEOMETRY.separation_arcsec if separation_arcsec is None else separation_arcsec
    rows = []
    for xi in xi_grid:
        p = string_crossing_probability(sep, xi)
        rows.append({
            "xi": xi, "separation_arcsec": sep,
            "p_per_system": p,
            "one_in_N": 1.0 / p if p > 0 else np.inf,
            "N_for_1_expected": 1.0 / p if p > 0 else np.inf,
            "N_for_3_expected": 3.0 / p if p > 0 else np.inf,
        })
    return rows


# =======================================================================================
# Conditional versus unconditional exclusion
# =======================================================================================

@dataclass
class ExclusionResult:
    label: str
    delta_theta_limit_deg: float
    en_limit_conditional: float
    n_systems: int
    xi: float
    p_per_system: float
    expected_hits: float
    unconditional_exclusion: bool
    n_systems_for_3_expected: float


def exclusion_from_limit(delta_theta_limit_deg: float, label: str,
                         n_systems: int = 1, xi: float = 100.0,
                         separation_arcsec: Optional[float] = None,
                         winding_number: int = 1) -> ExclusionResult:
    """
    Translate an achromatic-residual upper limit into an E/N statement, correctly
    separating the two logical levels.

    CONDITIONAL statement (what a single system gives):
        "IF a string pierced the image loop with winding n, THEN |E/N| <= limit / (n
        alpha_EM/2)."
        This is a valid statement, but its premise holds with probability p ~ 1e-3 at best.

    UNCONDITIONAL statement (what a survey gives):
        To exclude the joint hypothesis {strings exist with density xi} AND {E/N > value},
        the expected number of pierced systems must be large enough that a non-detection is
        informative. Requiring mu = N p >= 3 gives a 95%-confidence Poisson exclusion.

    Almost every "projection" in the earlier stages of this pipeline was implicitly the
    conditional statement being reported as though it were unconditional. It is not.
    """
    sep = GEOMETRY.separation_arcsec if separation_arcsec is None else separation_arcsec
    p = string_crossing_probability(sep, xi)
    mu = n_systems * p
    return ExclusionResult(
        label=label,
        delta_theta_limit_deg=delta_theta_limit_deg,
        en_limit_conditional=anomaly_from_angle(delta_theta_limit_deg, winding_number),
        n_systems=n_systems, xi=xi, p_per_system=p, expected_hits=mu,
        unconditional_exclusion=bool(mu >= 3.0),
        n_systems_for_3_expected=3.0 / p if p > 0 else np.inf,
    )


def model_reach(delta_theta_limit_deg: float, winding_number: int = 1) -> List[Dict]:
    """
    Which E/N benchmarks fall inside the CONDITIONAL reach of a given angle limit?
    A model with |E/N| above the limit would have produced a larger residual than observed,
    so it is excluded -- conditional on a string having crossed.
    """
    en_lim = anomaly_from_angle(delta_theta_limit_deg, winding_number)
    rows = []
    for name, en in BENCHMARKS.items():
        rows.append({
            "model": name, "E_over_N": en,
            "predicted_angle_deg": angle_from_anomaly(en, winding_number),
            "en_limit": en_lim,
            "excluded_if_string_crossed": bool(abs(en) > en_lim),
        })
    return rows


def survey_requirement(target_en: float, xi: float = 100.0,
                       separation_arcsec: Optional[float] = None,
                       sigma_deg: float = 0.9, winding_number: int = 1) -> Dict:
    """
    Number of lensed systems needed for an UNCONDITIONAL 95% exclusion of a given E/N,
    requiring both (a) mu = N p >= 3 pierced systems, and (b) the per-system sensitivity
    to actually see the signal if present.
    """
    sep = GEOMETRY.separation_arcsec if separation_arcsec is None else separation_arcsec
    p = string_crossing_probability(sep, xi)
    signal = angle_from_anomaly(target_en, winding_number)
    detectable = signal >= 3.0 * sigma_deg
    return {
        "target_en": target_en, "signal_deg": signal, "xi": xi,
        "p_per_system": p,
        "n_for_3_expected_hits": 3.0 / p if p > 0 else np.inf,
        "per_system_detectable": detectable,
        "sigma_required_deg": signal / 3.0,
        "sigma_current_deg": sigma_deg,
    }


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 220)

    print("AGRAWAL-HOOK-HUANG Eq. (6.2) FOR CLASS B1152+199")
    print("=" * 92)
    print(f"   image separation beta = {GEOMETRY.separation_arcsec} arcsec")
    print(f"   enclosed area A_enc   = {enclosed_area_mpc2(GEOMETRY.separation_arcsec):.2f} Mpc^2")
    print()
    print(pd.DataFrame(probability_table()).to_string(index=False,
                                                      float_format=lambda v: f"{v:.4g}"))
    print(f"\n   direct evaluation xi A_enc H0^2 at xi=100: {p_direct(GEOMETRY.separation_arcsec):.3e}"
          f"  (scaling form: {string_crossing_probability(GEOMETRY.separation_arcsec):.3e})")

    print("\n\nE/N MODEL WINDOWS")
    print("=" * 92)
    print("   Source: Agrawal, Fan, Reece & Wang, arXiv:1709.06085v2 (VERIFIED).\n")
    print(f"   {'model':22s} {'E/N':>10s} {'ALP angle':>12s} {'QCD C':>10s} {'QCD angle':>12s}")
    for fam, w in MODEL_WINDOWS.items():
        for kind in ["standard", "max"]:
            en = w[kind]
            print(f"   {fam + ' ' + kind:22s} {en:10.4f} "
                  f"{angle_from_anomaly(en):11.4f}d "
                  f"{effective_coefficient(en, True):10.4f} "
                  f"{angle_from_anomaly(en, use_qcd_ir_term=True):11.4f}d")
    print("\n   ALP column (default): C = E/N. QCD column: C = E/N - 1.92 (AFRW Eq. 1.4).")
    print("   This project targets ultralight ALP strings, so the ALP column applies.")


# =======================================================================================
# AMBIENT AXION RADIATION BOUND  (AHH Eq. 4.21 and Figure 10)   -- added in this revision
# =======================================================================================
#
# AHH normalize the coupling as L = (A alpha/4 pi)(a/f) F Ftilde (their Eq. 2.1), so one
# winding rotates by Delta Phi = A alpha_EM (their Eq. 2.2 with Delta a = 2 pi f). Matching to
# Delta chi = n (alpha_EM/2)(E/N) gives  A = (E/N)/2.
#
# The string network radiates axions. AHH (p. 18-19, printed) estimate the strongest bound by
# taking all radiation to oscillate fast at one frequency; the Planck polarization washout
# constraint of Fedderke, Graham & Rajendran (arXiv:1903.02666) then reads
#     (A alpha_EM / pi)(a/f) <= 0.15                                    (AHH Eq. 4.21)
# and with the radiation energy equal to the string energy, A <~ O(10). Their Figure 10 draws
# the excluded region in the (A, xi) plane; its boundary, digitised from the page image, runs
# from A ~ 41 at xi = 1 to A ~ 0.55 at xi = 1e4, slope -0.47 in log-log, i.e. a/f ~ sqrt(xi).
# A fixed-slope fit gives
#     A_max(xi) = 47 xi^(-1/2),   (E/N)_max(xi) = 94 xi^(-1/2),
# which reproduces their A <~ O(10) at xi ~ 22. The figure caption calls it an "estimated
# constraint", and the text an estimate of "the strongest that this bound could be": it is
# an INDICATIVE upper boundary, used here to mark which parameter space is already disfavoured.
#
# Why it is a bound and not a nuisance for lensed quasars: both images show the same source,
# so the ambient field enters Delta theta only through a(t) - a(t + Delta t), suppressed by
# 2|sin(m Delta t / 2)| ~ m Delta t. For ultralight strings (m < H) this is negligible.

# Version 1.0: the digitized boundary A_max = 47 xi^(-1/2) [(E/N)_max = 94 xi^(-1/2)]
# is SUPERSEDED by the bound evaluated from AHH Eqs. (4.5) and (4.21), xi A^2 <= 3.2e3, i.e.
# (E/N)_max = 113.1 xi^(-1/2), the value of the quad and quantization analyses
# (unified_constants.en_max_ambient; changed from an earlier version).
AMBIENT_A0 = float(a_max_ambient(1.0))      # 56.57


def xi_min_unconditional(n_sys, separation_arcsec=None):
    """Smallest xi at which n_sys systems contain mu = 3 pierced loops."""
    sep = GEOMETRY.separation_arcsec if separation_arcsec is None else separation_arcsec
    return 3.0 / (np.asarray(n_sys, float) * string_crossing_probability(sep, 1.0))


def ul_required_deg(n_sys, separation_arcsec=None):
    """
    Per-system 95% upper limit on |Delta theta| needed for an unconditional exclusion from
    n_sys systems to reach BELOW the ambient-radiation boundary, i.e. to exclude anything not
    already disfavoured: UL_req = (alpha_EM/2) (E/N)_max(xi_min(n_sys)).
    """
    return CHI_QUANTUM_DEG * en_max_ambient(xi_min_unconditional(n_sys, separation_arcsec))


def ambient_differential_suppression(m_ev, delta_t_days):
    """2|sin(m Delta t/2)|: fraction of the ambient rotation surviving in Delta theta."""
    hbar_ev_s = 6.582119569e-16
    return 2.0 * np.abs(np.sin(0.5 * np.asarray(m_ev) * delta_t_days * 86400.0 / hbar_ev_s))
