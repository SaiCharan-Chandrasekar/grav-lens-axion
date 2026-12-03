"""
run_faraday_coverage.py  (gravlensax)
===================================================================
Two checks of the Faraday-variability treatment of CLASS B1152+199 (faraday_joint.py) that the
summary-level analysis needs because only five recent epochs constrain three scale parameters.

1. COVERAGE OF ESTIMATING THE SCALES ON THE SAME EPOCHS.  The scales (tau, s, w) are inferred from
   the same five epochs whose combination they then inflate. Pseudo-data are drawn from the
   hierarchical model (Eq. (hier) of the Supplemental Material) with the quoted per-epoch errors and
   lambda_eff of the five 2022 epochs, a true common differential angle c = 0 and true scales at
   (i) zero (quoted errors only), (ii) the posterior medians of the real data, and (iii) twice those;
   the COMPLETE procedure (posterior over the scales on the grid, GLS intercept per grid point,
   mixture) is repeated on every realisation, and the fraction of 68% and 95% central intervals that
   contain c is recorded with its binomial error, for the joint-covariance mixture (adopted) and the
   inflate-and-combine estimate that treats the epochs as independent.

2. JOINT REFIT WITH SOURCE VARIABILITY AND CROSS-IMAGE CALIBRATION COVARIANCE.  On the real data:
   (a) the achromatic excess w is split into the source-variability term A1 of the unified nuisance
   model (rough benchmark 0.68 deg, smooth 3.04 deg per epoch) held fixed, plus a free remainder;
   (b) the angle and RM errors of the two images are given a correlation rho = -0.3, 0, +0.3, which
   changes the error of the differential pair as sigma_A^2 + sigma_B^2 - 2 rho sigma_A sigma_B.
   The posterior median and 68%/95% interval of the five-epoch differential angle are reported for
   each variant.

USAGE   cd B1152+199 && python run_faraday_coverage.py [--n 300] [--grid 21]
OUTPUT  caches/B1152+199/faraday_coverage.json
RUNTIME ~6 min on one core with the defaults (each realisation evaluates the full scale grid).
REQUIREMENTS numpy; deshmukh_data.py, faraday_screen.py, faraday_joint.py.
"""
import argparse
import json
import os
import time

import numpy as np

from deshmukh_data import LAMBDA2_EFF
from faraday_joint import K_LEAK, _gls_point
from faraday_screen import GRID_RANGES, _datasets

import _unified_path                                             # noqa: F401
from paths import CACHE_B1152


def posterior_c(x, y, sx, sy, k, n, w_fixed=0.0, ranges=GRID_RANGES["diff"], ndraw=4000, seed=0):
    tau = np.linspace(0, ranges[0], n); s = np.linspace(0, ranges[1], n); w = np.linspace(0, ranges[2], n)
    L = np.empty((n, n, n)); MJ = np.empty_like(L); VJ = np.empty_like(L); MI = np.empty_like(L); VI = np.empty_like(L)
    for i, ti in enumerate(tau):
        for j, sj in enumerate(s):
            for m, wm in enumerate(w):
                L[i, j, m], MJ[i, j, m], VJ[i, j, m], MI[i, j, m], VI[i, j, m] = \
                    _gls_point(x, y, sx, sy, k, ti, sj, np.hypot(wm, w_fixed))
    P = np.exp(L - L.max()); P /= P.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(P.size, size=ndraw, p=P.ravel())
    cj = MJ.ravel()[idx] + rng.normal(0, 1, ndraw) * np.sqrt(VJ.ravel()[idx])
    ci = MI.ravel()[idx] + rng.normal(0, 1, ndraw) * np.sqrt(VI.ravel()[idx])
    med = lambda g, ax: float(np.interp(0.5, np.cumsum(P.sum(axis=ax)) / P.sum(), g))
    return cj, ci, {"tau": med(tau, (1, 2)), "s": med(s, (0, 2)), "w": med(w, (0, 1))}


def covers(draws, truth=0.0):
    q = np.percentile(draws, [2.5, 15.866, 84.134, 97.5])
    return (q[1] <= truth <= q[2]), (q[0] <= truth <= q[3])


def coverage(n_real, n_grid, truths):
    _, ds = _datasets()
    x0, y0, sx, sy, _ = ds["diff"]
    k = K_LEAK
    out = []
    for name, (tau_t, s_t, w_t) in truths.items():
        rng = np.random.default_rng(abs(hash(name)) % 2 ** 31)
        hits = {"joint": [0, 0], "independent": [0, 0]}
        t0 = time.time()
        for r in range(n_real):
            ex = rng.normal(0, sx); d = rng.normal(0, s_t, sx.size); v = rng.normal(0, tau_t, sx.size)
            x = 20.0 + v + ex + d
            y = k * (ex + d) + rng.normal(0, sy) + rng.normal(0, w_t, sx.size)
            cj, ci, _ = posterior_c(x, y, sx, sy, k, n_grid, ndraw=3000, seed=r)
            for key, dr in (("joint", cj), ("independent", ci)):
                a, b = covers(dr); hits[key][0] += a; hits[key][1] += b
        row = {"truth": name, "tau": tau_t, "s": s_t, "w": w_t, "n": n_real}
        for key, (h68, h95) in hits.items():
            p68, p95 = h68 / n_real, h95 / n_real
            row[key] = {"cov68": p68, "cov68_err": float(np.sqrt(p68 * (1 - p68) / n_real)),
                        "cov95": p95, "cov95_err": float(np.sqrt(p95 * (1 - p95) / n_real))}
        out.append(row)
        print(f"  truth {name:28s} joint 68%: {row['joint']['cov68']:.3f}+/-{row['joint']['cov68_err']:.3f}  "
              f"95%: {row['joint']['cov95']:.3f}+/-{row['joint']['cov95_err']:.3f} | independent 68%: "
              f"{row['independent']['cov68']:.3f}  95%: {row['independent']['cov95']:.3f}  ({time.time()-t0:.0f} s)", flush=True)
    return out


def refit_variants(n_grid):
    tab, ds = _datasets()
    x, y, sx, sy, _ = ds["diff"]
    a, b = tab["a"], tab["b"]
    out = []
    for label, w_fix, rho in (("adopted", 0.0, 0.0), ("A1 rough 0.68 deg fixed", 0.68, 0.0),
                              ("A1 smooth 3.04 deg fixed", 3.04, 0.0),
                              ("rho = +0.3", 0.0, 0.3), ("rho = -0.3", 0.0, -0.3)):
        sxr = np.sqrt(a["sigma_RM"] ** 2 + b["sigma_RM"] ** 2 - 2 * rho * a["sigma_RM"] * b["sigma_RM"])
        syr = np.sqrt(a["sigma_theta"] ** 2 + b["sigma_theta"] ** 2 - 2 * rho * a["sigma_theta"] * b["sigma_theta"])
        cj, _, sc = posterior_c(x, y, sxr, syr, K_LEAK, n_grid, w_fixed=w_fix, ndraw=40000, seed=1)
        q = np.percentile(cj, [2.5, 16, 50, 84, 97.5])
        out.append({"variant": label, "median": float(q[2]), "lo68": float(q[1]), "hi68": float(q[3]),
                    "lo95": float(q[0]), "hi95": float(q[4]), "U95": float(np.percentile(np.abs(cj), 95)),
                    "scale_medians": sc})
        print(f"  {label:26s} c = {q[2]:+.2f}  68% [{q[1]:+.2f}, {q[3]:+.2f}]  95% [{q[0]:+.2f}, {q[4]:+.2f}]  "
              f"U95 {out[-1]['U95']:.2f}  scales {sc}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--grid", type=int, default=21)
    a = ap.parse_args()
    print("[refit variants, five 2022 epochs, differential pair]")
    ref = refit_variants(a.grid)
    sc = ref[0]["scale_medians"]
    truths = {"quoted errors only": (0.0, 0.0, 0.0),
              "posterior medians": (sc["tau"], sc["s"], sc["w"]),
              "twice the medians": (2 * sc["tau"], 2 * sc["s"], 2 * sc["w"])}
    print(f"[coverage, {a.n} realisations per truth, grid {a.grid}^3]")
    cov = coverage(a.n, a.grid, truths)
    os.makedirs(CACHE_B1152, exist_ok=True)
    json.dump({"refit": ref, "coverage": cov, "grid": a.grid, "lambda2_eff": list(map(float, LAMBDA2_EFF))},
              open(os.path.join(CACHE_B1152, "faraday_coverage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
