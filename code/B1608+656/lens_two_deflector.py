"""
lens_two_deflector.py  (gravlensax)
===============================================
Two-deflector macro-model of CLASS B1608+656 for the microlensing calculation: two singular
isothermal ellipsoids (G1, G2) and an external shear, started from the model of Koopmans et al.
(2003, ApJ 599, 70) as tabulated by Spingola & Barnacka (2020, MNRAS 494, 2312, Table 5) and fitted
to the VLBA image positions of the same paper (Table 4; relative to image A, arcsec).

Why a refit. With the parametrisation below (kappa = b / (2 sqrt(q^2 u^2 + v^2)) in the frame of the
major axis u, position angle PA measured east of north, image x axis as tabulated), the tabulated
values trace the four images back to source positions that differ by 0.11 arcsec, whereas the
published model reproduces them to microarcseconds; the tabulated parameters are therefore not
fully specified by the table (normalisation and angle conventions of the original software). The
refit keeps every parameter within a Gaussian prior centred on the tabulated value with the
tabulated error, and matches the four positions with a 0.5 mas tolerance. The fit moves the
strength b and position of G1 by about 8 tabulated errors (0.07 and 0.08 arcsec) and leaves the
other parameters within 2 errors; it is used only to supply kappa, gamma, the shear direction and
the magnification at each image, and the result is compared with the single-isothermal-sphere
model used in v1.2 (caches/B1608+656/micro_lensmodel.json) as a sensitivity test.

USAGE
    python lens_two_deflector.py         fit, print the per-image table, write
                                         caches/B1608+656/cache_2def/micro_lensmodel.json
                                         (schema of run_stokes.py)
RUNTIME  ~2 s.   REQUIREMENTS numpy, scipy.
"""
import json
import os
import shutil

import numpy as np
from scipy.optimize import least_squares

import _unified_path  # noqa: F401
from paths import CACHE_B1608, CACHE_B1608_2DEF

IMAGES = ["A", "B", "C", "D"]
POS = np.array([(0.0, 0.0), (-0.73781, -1.96098), (-0.75774, -0.45396), (1.13989, -1.25630)])
FLUX_RATIO_OBS = {"A": 2.006, "B": 1.0, "C": 1.028, "D": 0.342}       # Fassnacht et al. (2002), 8.5 GHz
NAMES = ["b1", "e1", "pa1", "b2", "e2", "pa2", "g", "pg", "x1", "y1", "x2", "y2"]
P0 = np.array([0.531, 0.4, 77.0, 0.288, 0.7, 69.2, 0.08, 7.0, 0.425, -1.071, -0.291, -0.929])
SD = np.array([0.008, 0.1, 1.0, 0.002, 0.1, 0.1, 0.01, 2.0, 0.009, 0.007, 0.008, 0.002])
SIG_POS = 0.0005          # arcsec, positional tolerance of the refit


def _rot(x, y, a):
    c, s = np.cos(a), np.sin(a)
    return c * x + s * y, -s * x + c * y


def _sie(x, y, b, q):
    s = np.sqrt(1.0 - q * q); psi = np.sqrt(q * q * x * x + y * y) + 1e-300
    return b / s * np.arctan(s * x / psi), b / s * np.arctanh(s * y / psi)


def deflection(x, y, p):
    d = dict(zip(NAMES, p)); ax = 0.0 * x; ay = 0.0 * y
    for b, e, pa, gx, gy in ((d["b1"], d["e1"], d["pa1"], d["x1"], d["y1"]),
                             (d["b2"], d["e2"], d["pa2"], d["x2"], d["y2"])):
        a = np.radians(90.0 + pa); u, v = _rot(x - gx, y - gy, a)
        au, av = _sie(u, v, b, 1.0 - e); a1, a2 = _rot(au, av, -a); ax = ax + a1; ay = ay + a2
    pg = np.radians(180.0 + d["pg"]); c2, s2 = np.cos(2 * pg), np.sin(2 * pg)
    return ax + d["g"] * (c2 * x + s2 * y), ay + d["g"] * (s2 * x - c2 * y)


def jacobian(x, y, p, h=1e-6):
    a = np.array(deflection(x + h, y, p)) - np.array(deflection(x - h, y, p))
    c = np.array(deflection(x, y + h, p)) - np.array(deflection(x, y - h, p))
    return np.array([[1 - a[0] / (2 * h), -c[0] / (2 * h)], [-a[1] / (2 * h), 1 - c[1] / (2 * h)]])


def residuals(p):
    src = np.array([np.array((x, y)) - np.array(deflection(x, y, p)) for x, y in POS]); s0 = src.mean(0)
    r = [np.linalg.solve(jacobian(x, y, p), s0 - s) / SIG_POS for (x, y), s in zip(POS, src)]
    return np.concatenate([np.ravel(r), (p - P0) / SD])


def image_properties(p):
    out = {}
    for im, (x, y) in zip(IMAGES, POS):
        J = jacobian(x, y, p); k = 1 - 0.5 * (J[0, 0] + J[1, 1])
        g1 = -0.5 * (J[0, 0] - J[1, 1]); g2 = -J[0, 1]; g = float(np.hypot(g1, g2)); mu = 1 / np.linalg.det(J)
        out[im] = {"kappa": float(k), "gamma": g, "mu": float(mu),
                   "phi_shear_deg": float(np.degrees(0.5 * np.arctan2(g2, g1))),
                   "parity": "minimum" if mu > 0 else "saddle", "a1": float(1 - k - g), "a2": float(1 - k + g)}
    return out


def main():
    r0 = residuals(P0)
    fit = least_squares(residuals, P0, x_scale=SD)
    pulls = (fit.x - P0) / SD
    props = image_properties(fit.x); muB = abs(props["B"]["mu"])
    print(f"tabulated parameters: position chi2 = {np.sum(r0[:8] ** 2):.3g} (0.5 mas tolerance)")
    print(f"refit:                position chi2 = {np.sum(fit.fun[:8] ** 2):.2f}; prior pulls "
          + " ".join(f"{n}={v:+.1f}" for n, v in zip(NAMES, pulls)))
    print(" img  kappa  gamma   mu     |mu|/|mu_B|  obs     a1      a2     shear PA")
    for im in IMAGES:
        r = props[im]
        print(f"  {im}  {r['kappa']:.3f}  {r['gamma']:.3f}  {r['mu']:+6.2f}  {abs(r['mu'])/muB:6.3f}   {FLUX_RATIO_OBS[im]:5.3f}"
              f"  {r['a1']:+.3f}  {r['a2']:+.3f}  {r['phi_shear_deg']:+6.1f}")
    from microlens_stokes import g_eff
    cdir = CACHE_B1608_2DEF; os.makedirs(cdir, exist_ok=True)
    out = {"model": "two singular isothermal ellipsoids + external shear (Koopmans et al. 2003 start, refit to "
                    "VLBA positions of Spingola & Barnacka 2020)",
           "params_fit": dict(zip(NAMES, fit.x.tolist())), "prior_pulls": dict(zip(NAMES, pulls.tolist())),
           "position_chi2": float(np.sum(fit.fun[:8] ** 2)), "summed_abs_mu": float(sum(abs(props[i]["mu"]) for i in IMAGES)),
           "images": [dict(image=i, G_eff=float(g_eff(props[i]["kappa"], props[i]["gamma"])),
                           flux_ratio_model=abs(props[i]["mu"]) / muB, flux_ratio_observed=FLUX_RATIO_OBS[i], **props[i])
                      for i in IMAGES]}
    json.dump(out, open(os.path.join(cdir, "micro_lensmodel.json"), "w"), indent=1)
    shutil.copy(os.path.join(CACHE_B1608, "micro_scenarios.json"), os.path.join(cdir, "micro_scenarios.json"))
    print(f"summed |mu| = {out['summed_abs_mu']:.1f}; written caches/B1608+656/cache_2def/micro_lensmodel.json")
    return out


if __name__ == "__main__":
    main()
