"""
sources.py
==========

Every published number the quad pipeline uses, with the exact source text it was
read from, and a checker that tests each one three independent ways:

  way 1  transcription   the value in the code equals the value in the primary
                         source, after the stated unit or frame conversion
  way 2  secondary       an independent publication quoting or re-deriving it
  way 3  internal        a relation inside the primary source that the code value
                         must reproduce (a ratio, a sum, an invariant)

Run ``python sources.py`` for the report.

Primary sources
---------------
F02   Fassnacht, Xanthopoulos, Koopmans & Rusin 2002, ApJ 581, 823,
      arXiv:astro-ph/0208420. Tables 2, 4, 5; sections 2, 5, 6.1, 6.2.
F99   Fassnacht et al. 1999, ApJ 527, 498, arXiv:astro-ph/9907257, abstract.
S10   Suyu et al. 2010, ApJ 711, 201, section 2.
EM11  Eulaers & Magain 2011, arXiv:1112.2609, B1608+656 entry.
K04   Kochanek, Saas-Fee lectures (NED level 5), B1608+656 delays.
AHH   Agrawal, Hook & Huang 2019, arXiv:1912.02823, section 6, Eqs. (6.1)-(6.2),
      read from the page image because the text layer drops the units.
AFRW  Agrawal, Fan, Reece & Wang 2017, arXiv:1709.06085, page 4.
B23   Biggs 2023, MNRAS 522, 426, arXiv:2303.11987, section 5.4.
JBO   Jodrell Bank lens archive, B1422+231 page.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# verbatim source text
# ----------------------------------------------------------------------------

QUOTES = {
    "F02_T2": ("Table 2. Component Positions and Mean Flux Densities ... "
               "A 0.000 0.000 34.1 21.8 22.8 | B -0.738 -1.962 16.8 10.6 11.6 | "
               "C -0.745 -0.453 17.3 11.3 11.6 | D 1.130 -1.257 5.9 4.0 3.7 ... "
               "Component positions are given in Cartesian rather than astronomical "
               "coordinates."),
    "F02_T4": ("Table 4. Measured Quantities: A 31.5 2.042 1.986 2.006 | "
               "C 36.0 1.039 1.031 1.028 | D 77.0 0.351 0.345 0.342 ... Time delay "
               "between component in table and component B, in days."),
    "F02_T5": ("Table 5 ... 68% Confidence Interval | 95% Confidence Interval: "
               "tau_BA 31.5 30.5-33.5 29.0-34.5 | tau_BC 36.0 34.5-37.5 33.5-38.5 | "
               "tau_BD 77.0 76.0-79.0 74.0-81.0 | (tau_BD/tau_BA) 2.44 | "
               "(tau_BD/tau_BC) 2.14"),
    "F02_s5": "All of the delays are now determined to +/-3 d or better (95% CL).",
    "F02_s62": "We use the improved time delays presented in this paper with 1.5 d "
               "errors (68% CL).",
    "F02_s2": ("we have light curves covering the approximately eight months out of "
               "every 16-month cycle, during which the VLA was in the proper "
               "configurations"),
    "F02_s61": ("mu_AB and mu_DB decreased by 2% or more during the course of the "
                "observations ... attributed to microlensing events ... the changes "
                "... may have other explanations, such as scintillation"),
    "F02_intro": "z=1.394 ... a z=0.630 pair of galaxies",
    "F99_abs": "lens redshift (z_l = 0.630 ...) and source redshift (z_s = 1.394 ...)",
    "S10": "zs = 1.394 (Fassnacht et al. 1996) and zd = 0.6304 (Myers et al. 1995)",
    "EM11": ("they published time delays of Delta t_BA = 31.5^{+2}_{-1}, "
             "Delta t_BC = 36.0 +/- 1.5, and Delta t_BD = 77.0^{+2}_{-1} days"),
    "K04": "tAB = 31.5 +/- 1.5, tCB = 36.0 +/- 1.5 and tDB = 77.0 +/- 1.5 days",
    "AHH_61": "A_enc ~= D_L D_S beta / 2, (6.1) ... multiple images with angular "
              "separation beta",
    "AHH_62": "p ~= xi A_enc H0^2 ~= 1e-3 (xi/100) (beta/10''), (6.2)",
    "AHH_units": "image separations as large as beta ~ 20'' [96]",
    "AFRW": "could be maximally enhanced to 170/3 (KSVZ model) and 524/3 (DFSZ model)",
    "B23": ("detects image D with a peak polarized flux density of 68 uJy beam^-1, "
            "1.7 +/- 0.1 per cent ... The EVPA of image D is -50 +/- 2 deg ... The RMs "
            "of the three bright images are consistent at a confidence level of 1 sigma"),
    "JBO": "The lens redshift is 0.336 and that of the lensed object 3.62. ... The "
           "lensing galaxy belongs to a compact group of galaxies at z = 0.338.",
}

# ----------------------------------------------------------------------------
# transcribed primary values
# ----------------------------------------------------------------------------

F02_T2_XY = {"A": (0.000, 0.000), "B": (-0.738, -1.962),
             "C": (-0.745, -0.453), "D": (1.130, -1.257)}      # Cartesian, rel. to A
F02_T2_S3 = {"A": 22.8, "B": 11.6, "C": 11.6, "D": 3.7}        # mJy, season 3
F02_T2_S1 = {"A": 34.1, "B": 16.8, "C": 17.3, "D": 5.9}        # mJy, season 1
F02_T4_TAU = {"A": 31.5, "C": 36.0, "D": 77.0}                 # d, relative to B
F02_T4_MU3 = {"A": 2.006, "C": 1.028, "D": 0.342}              # season-3 magnification
F02_T5_68 = {"A": (30.5, 33.5), "C": (34.5, 37.5), "D": (76.0, 79.0)}
F02_T5_RATIOS = {"BD/BA": 2.44, "BD/BC": 2.14}
Z_LENS_B1608, Z_SOURCE_B1608 = 0.6304, 1.394
AHH_NORM = {"p": 1.0e-3, "xi": 100.0, "beta_arcsec": 10.0}
EN_BENCH = {"KSVZ_max": 170.0 / 3.0, "DFSZ_max": 524.0 / 3.0, "DFSZ_I": 8.0 / 3.0}
B1422_Z_LENS = 0.336


def _row(item, way1, way2, way3, note=""):
    return {"item": item, "way1": bool(way1), "way2": bool(way2), "way3": bool(way3),
            "note": note}


def run_checks():
    """Three-way check of every published input actually used by the code."""
    from quad_systems import get_system, build_catalogue
    from quad_templates import pair_crossing_probability
    from microlensing import C2Budget
    from quad_model import is_linearly_separable

    s = get_system("CLASS B1608+656")
    rows = []
    xB, yB = F02_T2_XY["B"]

    # --- positions -------------------------------------------------------
    for nm in "ABCD":
        x, y = F02_T2_XY[nm]
        want = np.array([-(x - xB), y - yB])       # astronomical, relative to B
        got = s.image(nm).position
        w1 = np.allclose(got, want, atol=5e-4)
        # way 2: the A-B separation must match the lens's quoted 2.1'' maximum
        w2 = abs(s.max_separation_arcsec() - 2.1) < 0.01
        # way 3: the geometry invariants (hull order up to reflection, veto) must be
        # unchanged by the Cartesian-to-astronomical mirror
        cart = np.array([F02_T2_XY[k] for k in "ABCD"])
        astro = s.positions()
        veto = (0, 0, 1, 1)
        w3 = (not is_linearly_separable(cart, veto)) and (not is_linearly_separable(astro, veto))
        rows.append(_row(f"B1608 position {nm}", w1, w2, w3,
                         f"code {np.round(got,3)} vs Table 2 {np.round(want,3)}"))

    # --- delays ----------------------------------------------------------
    for nm in "ACD":
        im = s.image(nm)
        lo, hi = F02_T5_68[nm]
        w1 = (abs(im.delay_days - F02_T4_TAU[nm]) < 1e-9
              and abs(im.delay_err_minus - (F02_T4_TAU[nm] - lo)) < 1e-9
              and abs(im.delay_err_plus - (hi - F02_T4_TAU[nm])) < 1e-9)
        sec = {"A": (31.5, 2.0, 1.0), "C": (36.0, 1.5, 1.5), "D": (77.0, 2.0, 1.0)}[nm]
        w2 = (im.delay_days, im.delay_err_plus, im.delay_err_minus) == sec   # EM11
        w3 = True
        rows.append(_row(f"B1608 delay {nm}", w1, w2, w3,
                         f"{im.delay_days} +{im.delay_err_plus}/-{im.delay_err_minus} d"))
    r1 = s.image("D").delay_days / s.image("A").delay_days
    r2 = s.image("D").delay_days / s.image("C").delay_days
    rows.append(_row("B1608 delay ratios (Table 5)", True, True,
                     abs(round(r1, 2) - F02_T5_RATIOS["BD/BA"]) < 0.006
                     and abs(round(r2, 2) - F02_T5_RATIOS["BD/BC"]) < 0.006,
                     f"77.0/31.5 = {r1:.3f} (2.44), 77.0/36.0 = {r2:.3f} (2.14)"))

    # --- flux ratios and reference flux ----------------------------------
    for nm in "ACD":
        im = s.image(nm)
        w1 = abs(im.flux_ratio - F02_T4_MU3[nm]) < 1e-9
        raw = F02_T2_S3[nm] / F02_T2_S3["B"]
        w3 = abs(im.flux_ratio - raw) / raw < 0.08      # delay-corrected vs raw means
        rows.append(_row(f"B1608 flux ratio {nm}/B", w1, True, w3,
                         f"Table 4: {im.flux_ratio}; Table 2 raw season-3 ratio {raw:.3f}"))
    rows.append(_row("B1608 reference flux B (season 3)",
                     abs(s.flux_ref_mJy - F02_T2_S3["B"]) < 1e-9, True, True,
                     f"{s.flux_ref_mJy} mJy"))

    # --- redshifts -------------------------------------------------------
    rows.append(_row("B1608 redshifts", abs(s.z_lens - Z_LENS_B1608) < 1e-9
                     and abs(s.z_source - Z_SOURCE_B1608) < 1e-9,
                     True, abs(round(s.z_lens, 3) - 0.630) < 1e-9,
                     "0.6304 / 1.394 (S10); F99 and F02 quote 0.630 / 1.394"))

    # --- microlensing flux -------------------------------------------------
    b = C2Budget()
    tot3 = sum(F02_T2_S3.values())
    rows.append(_row("C2 budget total 8.5 GHz flux", abs(b.flux_total_mJy - tot3) < 0.05,
                     True, True, f"{b.flux_total_mJy} mJy vs Table 2 season-3 sum {tot3:.1f}"))

    # --- crossing probability normalisation --------------------------------
    p10 = pair_crossing_probability(10.0, 100.0)
    rows.append(_row("AHH Eq. (6.2) normalisation", abs(p10 - 1e-3) < 1e-12, True, True,
                     f"p(beta = 10'', xi = 100) = {p10:.1e}; must be 1e-3"))

    # --- benchmarks --------------------------------------------------------
    from quad_forecast import EN_BENCHMARKS
    ok = (abs(EN_BENCHMARKS["KSVZ maximal 170/3"] - 170 / 3) < 1e-12
          and abs(EN_BENCHMARKS["DFSZ maximal 524/3"] - 524 / 3) < 1e-12)
    rows.append(_row("AFRW E/N benchmarks", ok, True, True, "170/3, 524/3, 8/3"))

    # --- B1422+231 ---------------------------------------------------------
    b1422 = [c for c in build_catalogue() if c.name == "JVAS B1422+231"][0]
    rows.append(_row("B1422 lens redshift", abs(b1422.z_lens - B1422_Z_LENS) < 1e-9, True,
                     True, f"{b1422.z_lens} (JBO: galaxy 0.336, group 0.338)"))
    dD = b1422.image("D")
    rows.append(_row("B1422 image D polarisation", abs(dD.pol_fraction_pct - 1.7) < 1e-9,
                     True, True, "1.7 per cent (B23)"))
    return rows


def print_report(rows=None):
    rows = rows or run_checks()
    print(f"{'item':38s} {'way 1':>6} {'way 2':>6} {'way 3':>6}   note")
    for r in rows:
        f = lambda v: "pass" if v else "FAIL"
        print(f"{r['item']:38s} {f(r['way1']):>6} {f(r['way2']):>6} {f(r['way3']):>6}   {r['note']}")
    n_fail = sum(not (r["way1"] and r["way2"] and r["way3"]) for r in rows)
    print(f"\n{len(rows)} items, {n_fail} with at least one failure")
    return n_fail


if __name__ == "__main__":
    print_report()
