"""
export_target_inputs.py  (quantization-test codebase)
=====================================================

Exports the per-target error model of the reference quad, CLASS B1608+656, from the cached
results of the quad codebase into inputs/survey_target_inputs.npz. The survey calculation
(run_survey.py) uses this file only; it imports no module of the quad codebase, so the two
codebases stay separate, as the double-lens inputs already are (inputs/b1152_six_epoch_inputs.npz).

WHAT IS EXPORTED
    For the coverage X+Ku+K in the VLA A and B configurations over 4.4 yr at 45 d cadence
    (21 usable epochs, 3 bands each, so 63 band-epochs: t hours per band per epoch is
    T = 63 t hours on source; t = 16 h is the nominal 1008 h):
      C3_1h_cal       (3, 3)  statistical covariance of the three contrasts Theta_i - Theta_B
                              (i = A, C, D) at t = 1 h, multiplied by the Fisher calibration
                              1.10^2 used in the quad codebase                        [deg^2]
      lift            (3, 4)  E: 4-image offsets -> contrasts relative to image B
      windings        (6, 4)  the admissible winding patterns (0/1 per image A, B, C, D)
      shares          (6,)    Crofton shares of those patterns, normalized to one
      scen_names      (5,)    source-structure scenarios of the quad codebase
      s_static_deg    (5, 4)  per-image static floor: base floor (run_reach.SIGMA_BASE_DEG, 0.0167 deg) in quadrature with the
                              static microlensing offset (stellar fraction 0.2, 0.3 Msun,
                              600 km/s), for each scenario                            [deg]
      taus_deg        (3,)    within-epoch Faraday widths 0, 0.25, 0.7 deg (per image per
                              epoch; averages as tau^2 / 21)
      n_epoch, band_epochs    21, 63
      p_quad_xi1, beta_eff_arcsec, hull_perimeter_arcsec   crossing probability per unit xi
                              of B1608+656 and its effective size (half the hull perimeter)
      check_t_hr, check_en95_freq (5, 3)   frequentist E/N_95 = 1.96 max_k s_k at 4, 16, 64 h
                              per band per epoch, recomputed by the quad codebase's own
                              functions; run_survey.py reproduces them from the exported
                              matrices as a consistency test.

    The total contrast covariance at t hours per band per epoch is
        Sigma(t) = C3_1h_cal / t + N(s_tot),   s_tot,i^2 = s_static,i^2 + tau^2 / n_epoch,
        N(s) = diag(s_i^2, i != B) + s_B^2 1 1^T.

USAGE
    python export_target_inputs.py --quad-dir PATH_TO_QUAD_CODEBASE
        (default code/B1608+656; it reads caches/B1608+656/; < 5 s)

REQUIREMENTS
    numpy, scipy; the quad modules (code/B1608+656) and caches/B1608+656/. Runtime < 5 s,
    any machine.
"""

import os, sys, argparse
import numpy as np

from paths import INPUTS, CODE_B1608, CACHE_B1608

OUT = os.path.join(INPUTS, "survey_target_inputs.npz")
COVERAGE = "X+Ku+K in A and B"
YEARS = 4.4
TAUS_DEG = [0.0, 0.25, 0.7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quad-dir", default=CODE_B1608)
    a = ap.parse_args()
    qd = os.path.abspath(a.quad_dir)
    sys.path.insert(0, qd)
    cwd = os.getcwd(); os.chdir(qd)
    try:
        import run_reach as rr
        from quad_forecast import FISHER_CALIBRATION
        from quad_templates import lift_matrix
        cache = CACHE_B1608
        q3r = rr.load(cache, "q3r_realistic.json"); ms = rr.load(cache, rr.MICRO_TABLE)   # Unified v1.0: the Stokes-map table used by run_reach
        q1 = rr.load(cache, "q1_templates.json"); q4 = rr.load(cache, "q4_reach.json")
        sh = rr.shares(cache)
        g = q3r["grid"][f"{COVERAGE}|{YEARS:g}|global"]
        C3, n_ep = np.array(g["C3"], float), int(g["n_A"] + g["n_B"])
        lift = lift_matrix(4, rr.I_REF)
        wind = np.array([w for w, ok in zip(rr.TEMPLATES, rr.ADMISSIBLE) if ok], int)
        shares = np.array([sh.get(tuple(int(c) for c in w), 0.0) for w in wind]); shares /= shares.sum()
        names, sstat, chk = [], [], []
        for name, sc in rr.SURVEY_SCEN.items():
            so = np.zeros(4) if sc["family"] is None else \
                rr.static_offsets(sc["family"], sc["sigma"], 0.2, 0.3, 600.0, table=ms)
            names.append(name); sstat.append(rr.with_base(so))
            chk.append([rr.evaluate(C3, t, so, 0.0, n_ep, sh)[1]["profiled"] for t in (4.0, 16.0, 64.0)])
        np.savez(OUT, C3_1h_cal=FISHER_CALIBRATION ** 2 * C3, lift=lift, windings=wind, shares=shares,
                 image_names=np.array(rr.NAMES), i_ref=rr.I_REF, scen_names=np.array(names),
                 s_static_deg=np.array(sstat), taus_deg=np.array(TAUS_DEG), n_epoch=n_ep,
                 band_epochs=3 * n_ep, p_quad_xi1=q4["p_quad_xi1"], beta_eff_arcsec=q4["beta_eff_arcsec"],
                 hull_perimeter_arcsec=q1["hull_perimeter_arcsec"], check_t_hr=np.array([4.0, 16.0, 64.0]),
                 check_en95_freq=np.array(chk), coverage=COVERAGE, years=YEARS)
    finally:
        os.chdir(cwd)
    print(f"wrote {OUT}")
    for n_, s_, c_ in zip(names, sstat, chk):
        print(f"  {n_:30s} static floor A,B,C,D = {np.round(s_, 4)} deg;  E/N95 at 4/16/64 h = {np.round(c_, 2)}")


if __name__ == "__main__":
    main()
