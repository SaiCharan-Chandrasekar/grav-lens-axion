"""
axion_endpoint_check.py  (quad analysis, CLASS B1608+656)
==========================================================

PURPOSE: run_axion_background.py simulates a GENERAL coherent background (independent Rayleigh
amplitude and uniform phase per image). The physical endpoint form (Fedderke et al. 2019, Agrawal et al.
2020) has ONE amplitude K and ONE phase, each image seeing the source field at its own emission time:
    rotation_i(t) = K cos(2 pi (t - Dt_i) / P + phi),   Dt = 31.5, 0, 36, 77 d for A, B, C, D,
so the contrast with B is 2 K sin(pi Dt_iB / P) times a sinusoid. This script simulates the endpoint form
on the same schedule, noise and static offsets, scores it with the thresholds stored in
caches/B1608+656/axion_background.json (no new null simulations), and compares the false-alarm
probabilities with those of the general model in the same (P, A) cells. A is the rms per-image
amplitude in both models (K Rayleigh with <K^2> = A^2), so the per-image rotation is matched.

USAGE:        python axion_endpoint_check.py [--n-cell 4000]
OUTPUT:       caches/B1608+656/axion_endpoint_check.json (the physical model of figS_axion_background)
REQUIREMENTS: numpy, scipy; run_axion_background.py, survey_model.py, paths.py.
RUNTIME:      about 5-10 min on one core (VLA schedule only); any laptop.
"""
import argparse, json, os, time
import numpy as np

import _unified_path                                                    # noqa: E402,F401
import run_axion_background as AB                                       # noqa: E402
from paths import CACHE_B1608                                           # noqa: E402
import survey_model as SM                                               # noqa: E402

DELAYS_D = np.array([31.5, 0.0, 36.0, 77.0])                            # A, B, C, D (rows of SM.E_IMG)


def simulate_endpoint(S, n, rng, amp, period_d):
    ne = S["ne"]
    y = rng.standard_normal((n, 3 * ne)) @ S["L"].T
    K = amp * np.sqrt(rng.exponential(1.0, n))                          # Rayleigh, <K^2> = amp^2
    ph = rng.uniform(0, 2 * np.pi, n)
    w = 2 * np.pi / period_d
    arg = w * (S["days"][None, :] - DELAYS_D[:, None])                  # (4, ne)
    osc_img = K[:, None, None] * np.cos(arg[None, :, :] + ph[:, None, None])
    osc_con = np.einsum("ij,nie->nej", SM.E_IMG, osc_img)
    return (y + osc_con.reshape(n, 3 * ne)) @ S["Li"].T


def check_midpoint_form(days, K=1.0, phi=0.7):
    """Eq. (S40): the contrast injected above (difference of two delayed samples of one source sinusoid) equals
    2 K sin(pi Dt_ij / P) sin(2 pi (t - taubar_ij) / P + phi) with taubar_ij the midpoint of the two delays.
    Returns the largest deviation over the contrasts A-B, C-B, D-B and the periods of the grid."""
    dev = 0.0
    for P in (30.0, 100.0, 365.25, 495.0, 1000.0, 3652.5, 10957.5):
        w = 2 * np.pi / P
        con = SM.E_IMG.T @ (K * np.cos(w * (days[None, :] - DELAYS_D[:, None]) + phi))
        for c, i in enumerate((0, 2, 3)):
            dt = DELAYS_D[i] - DELAYS_D[1]; mid = (DELAYS_D[i] + DELAYS_D[1]) / 2
            dev = max(dev, np.abs(con[c] - 2 * K * np.sin(np.pi * dt / P) * np.sin(w * (days - mid) + phi)).max())
    return float(dev)


def main(n_cell):
    t0 = time.time()
    cache = json.load(open(os.path.join(CACHE_B1608, "axion_background.json")))["vla"]
    S = AB.setup(schedule="vla")
    dev = check_midpoint_form(S["days"])
    print(f"Eq. (S40) midpoint form vs delayed-sample injection: max deviation {dev:.1e}")
    assert dev < 1e-10
    fg = AB.freq_grid(S["days"]); bases = AB.make_bases(S, fg)
    prof = lambda Y: np.concatenate([AB.profiled_stat(S, Y[i:i + 2500], bases) for i in range(0, len(Y), 2500)])
    rng = np.random.default_rng(20261126)
    P_, A_ = cache["fpr"]["period_d"], cache["fpr"]["amp_deg"]
    out = {"n_cell": n_cell, "period_d": P_, "amp_deg": A_, "delays_d": DELAYS_D.tolist(),
           "thresholds": {k: cache[k] for k in ("threshold_naive", "threshold_profiled_no_osc", "threshold_profiled_worst_case")},
           "endpoint": {"naive": [], "profiled_no_osc_threshold": [], "profiled_worst_case_threshold": []},
           "general": {k: cache["fpr"][k] for k in ("naive", "profiled_no_osc_threshold", "profiled_worst_case_threshold")}}
    for P in P_:
        rn, rp, rw = [], [], []
        for a in A_:
            Y = simulate_endpoint(S, n_cell, rng, a, P)
            ln_, lp_ = AB.naive_stat(S, Y), prof(Y)
            rn.append(float(np.mean(ln_ >= cache["threshold_naive"])))
            rp.append(float(np.mean(lp_ >= cache["threshold_profiled_no_osc"])))
            rw.append(float(np.mean(lp_ >= cache["threshold_profiled_worst_case"])))
        out["endpoint"]["naive"].append(rn); out["endpoint"]["profiled_no_osc_threshold"].append(rp)
        out["endpoint"]["profiled_worst_case_threshold"].append(rw)
        print(f"P {P:7.0f} d  endpoint naive {np.round(rn, 4)}  general {np.round(cache['fpr']['naive'][P_.index(P)], 4)}")
        print(f"            endpoint two-stage {np.round(rp, 4)}  general {np.round(cache['fpr']['profiled_no_osc_threshold'][P_.index(P)], 4)}"
              f"  ({time.time() - t0:.0f} s)", flush=True)
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(os.path.join(CACHE_B1608, "axion_endpoint_check.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-cell", type=int, default=4000)
    main(ap.parse_args().n_cell)
