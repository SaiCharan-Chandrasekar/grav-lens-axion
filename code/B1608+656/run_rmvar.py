#!/usr/bin/env python3
"""
run_rmvar.py
============

Monte Carlo test of how time-variable and within-epoch Faraday structure
propagates into the topological amplitude, for the four treatments of
rm_epochs.propagate: static, free, hier, hier+inflate.

Injected cases (all with E/N = 1 on the pattern {AC}|{BD}):
    0  none          constant rotation measures
    1  epoch         RM jumps between epochs, sigma_t = 30 rad/m^2
    2  intra         as 1, plus a 10 rad/m^2 change between the two sessions
                     (bands below and above 7 GHz) of every epoch
    3  complexity    as 1, plus a second Faraday-depth component of relative
                     weight 0.15 at an RM offset redrawn every epoch (rms 150 rad/m^2)

For each trial the per-epoch diagnostics of rm_epochs are computed, the five
treatments (static, free, hier, hier+inflate, hier+epoch) are fitted with M1, and the bias, reported error and pull of
Delta Theta_topo are recorded, together with the recovered sigma_t and the
fraction of image-epochs flagged for within-epoch structure.

Configuration: 12 epochs at 45 d cadence, 22 channels from 2 to 18 GHz in four
bands, fractional precision 1.5e-4 per channel; no other nuisance is switched on,
so that the Faraday terms are isolated.

Version 6.3: explicit within-epoch Faraday terms
-------------------------------------------------
The bands below 7 GHz are taken to be observed in a separate session of each
epoch (known from the observing log). Two further treatments fit the selected
within-epoch terms explicitly (rm_epochs.fit_bcd):
    hier+model        per-epoch RMs (hierarchical) + selected session screens dRMs
                      + selected second Faraday components (f, dRMcx)
    hier+session      session screen fitted in every image-epoch under a hierarchical
                      prior of fitted width sigma_s (no selection; the session split is
                      known from the observing log), plus selected second components
Selection is conditional on the joint model: the epoch-shared parameters are held
at their joint-fit values and each image-epoch is refitted with its local terms
only (local dRM; + dRMs; + second component, multi-start). A term is selected when
its chi^2 improvement exceeds a threshold calibrated first on mocks without
within-epoch structure (cases 0 and 1, seeds 690000+) at a false-selection rate of
1 per cent per image-epoch (stage --calibrate). The fit alternates the shared fit
and the local refits (block-coordinate descent, two selection passes), and the
amplitude error is the Gauss-Newton error over the full parameter vector, local
terms included, so the covariance of the extra terms with the rotation measures and
the amplitude, and the cost of the extra parameters, enter the reported error.
The validation runs use independent seeds (710000+), different from the
calibration seeds and from the version-6 runs (610000+), and repeat the complete
procedure (per-epoch fits, diagnosis, selection, joint fit) in every trial. Bias,
the rms pull, 68 and 95 per cent coverage of the reported error, and the selection
rates against the injected terms are recorded.

Usage
-----
    python run_rmvar.py --calibrate --n 60     # thresholds, ~15 min on 2 cores
    python run_rmvar.py --case 0 --n 100       # each case ~25 min on 2 cores
                                               # (about 30 s per trial and core)
    python run_rmvar.py --case 1 --n 100
    python run_rmvar.py --case 2 --n 100
    python run_rmvar.py --case 3 --n 100
    python run_rmvar.py --case 2 --n 60 --v6   # version-6 treatments and seeds only
    python run_rmvar.py --case 2 --add-session # add hier+session to an existing run
Output: caches/B1608+656/rmvar_threshold.json, caches/B1608+656/rmvar63_case<k>.json (version 6.3) or
caches/B1608+656/rmvar_case<k>.json (--v6). Options: --procs (default 2), --cache.

Requirements: numpy, scipy.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import b1608_cache

import os
# one BLAS thread per worker process: with multiprocessing on few cores, threaded
# BLAS in every worker oversubscribes the CPU and slows the fits by ~10x
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from quad_fit import fit_joint, rm_synthesis
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG
from quad_systems import BandSpec, TARGET, get_system
from rm_epochs import (conditional_null_statistics, decompose, epoch_fits, fit_bcd,
                       fit_with_epoch_offsets, propagate)

SYS = get_system(TARGET)
I_REF = SYS.image_names().index(SYS.ref_image)
BANDS = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
         BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]
CASES = [
    ("none", {}),
    ("epoch", {"RM_time_jitter_rad_m2": 30.0}),
    ("intra", {"RM_time_jitter_rad_m2": 30.0, "RM_intra_jitter_rad_m2": 10.0}),
    ("complexity", {"RM_time_jitter_rad_m2": 30.0, "faraday_complex_frac": 0.15,
                    "faraday_complex_sigma_rad_m2": 150.0}),
]
TREATMENTS = ["static", "free", "hier", "hier+inflate", "hier+epoch"]
TREATMENTS63 = ["hier", "hier+epoch", "hier+model", "hier+session"]
SPLIT_GHZ = 7.0
SEED_CAL, SEED_VAL = 690000, 710000
FALSE_RATE = 0.01


def make_data(case, seed):
    return generate(MockConfig(system=SYS, bands=BANDS, n_epochs=12, epoch_spacing_days=45.0,
                               anomaly_coefficient=1.0, winding_override=(1, 0, 1, 0),
                               sigma_pol_frac=1.5e-4, seed=seed, **CASES[case][1]))


def _cal_trial(args):
    """Conditional selection statistics (rm_epochs.conditional_null_statistics) of
    one mock without within-epoch structure."""
    case, seed = args
    d = make_data(case, seed)
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    ds, dc = conditional_null_statistics(d, dec, d.nu_GHz < SPLIT_GHZ, "M1", winding=d.truth["winding"],
                                         RM_init=R, i_ref=I_REF)
    return ds.ravel().tolist(), dc.ravel().tolist()


def calibrate(n, procs, cache):
    """Thresholds at a false-selection rate FALSE_RATE per image-epoch, from mocks
    without within-epoch structure (cases 0 and 1)."""
    t0 = time.time()
    jobs = [(c, SEED_CAL + 1000 * c + k) for c in (0, 1) for k in range(n)]
    with Pool(procs) as pool:
        rows = pool.map(_cal_trial, jobs)
    ds = np.concatenate([r[0] for r in rows]); dc = np.concatenate([r[1] for r in rows])
    thr_s = float(np.quantile(ds, 1 - FALSE_RATE)); thr_c = float(np.quantile(dc, 1 - FALSE_RATE))
    out = {"n_mocks": len(jobs), "n_image_epochs": int(ds.size), "false_rate": FALSE_RATE,
           "thr_session": thr_s, "thr_cx": thr_c,
           "chi2_1_quantile": float(__import__("scipy.stats").stats.chi2.isf(FALSE_RATE, 1)),
           "dchi2_session_quantiles": np.quantile(ds, [0.5, 0.9, 0.99, 0.999]).tolist(),
           "dchi2_cx_quantiles": np.quantile(dc, [0.5, 0.9, 0.99, 0.999]).tolist()}
    json.dump(out, open(os.path.join(cache, "rmvar_threshold.json"), "w"), indent=1)
    print(f"  {ds.size} null image-epochs: session threshold {thr_s:.2f} (chi2_1 gives "
          f"{out['chi2_1_quantile']:.2f}); second-component threshold {thr_c:.2f}")
    print(f"[calibrate] {time.time()-t0:.0f} s")


def one_trial63(args):
    """One validation mock: the four v6.3 treatments, the selection and its truth."""
    case, seed, thr_s, thr_c = args
    d = make_data(case, seed)
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    sm = d.nu_GHz < SPLIT_GHZ
    kw = dict(winding=d.truth["winding"], RM_init=R, i_ref=I_REF)
    out = {"sigma_t": [im["sigma_t"] for im in dec["images"]],
           "frac_flagged": float(np.mean([im["frac_flagged"] for im in dec["images"]]))}
    d2, prior = propagate(d, dec, "hier")
    fits = {"hier": (fit_joint(d2, "M1", rm_jitter_sigma=prior, **kw), None)}
    f, tau = fit_with_epoch_offsets(d, dec, "M1", return_tau=True, **kw)
    fits["hier+epoch"] = (f, tau)
    t0 = time.time()
    f, sel, info = fit_bcd(d, dec, sm, thr_s, thr_c, "M1", **kw)
    out["time_bcd_s"] = time.time() - t0
    fits["hier+model"] = (f, None)
    out["session_sel"] = sel["session_sel"].astype(int).tolist()
    out["cx_sel"] = sel["cx_sel"].astype(int).tolist()
    out["truth_intra_dRM"] = np.asarray(d.truth["intra_dRM"]).tolist()
    out["truth_cx_dRM"] = np.asarray(d.truth["cx_dRM"]).tolist()
    out["frac_session"] = float(sel["session_sel"].mean()); out["frac_cx"] = float(sel["cx_sel"].mean())
    out["n_extra_param"] = int(sel["session_sel"].sum() + 2 * sel["cx_sel"].sum())
    out["bcd_cycles"] = info["cycles"]; out["n_reselect"] = info["n_reselect"]
    out.update(_trial_session(d, dec, sm, thr_s, thr_c, kw, fits))
    for t, (f, tau) in fits.items():
        out[t] = {"q": f.dchi_topo_deg, "err": f.dchi_topo_err_deg, "chi2_red": f.chi2_red,
                  "tau_deg": None if tau is None else np.asarray(tau).tolist()}
    return out


def _trial_session(d, dec, sm, thr_s, thr_c, kw, fits):
    """Treatment hier+session: session screen in every image-epoch under a
    hierarchical prior of fitted width sigma_s, selected second components."""
    t0 = time.time()
    f, sel, info = fit_bcd(d, dec, sm, thr_s, thr_c, "M1", session_all=True, **kw)
    fits["hier+session"] = (f, None)
    return {"time_session_s": time.time() - t0, "sigma_s": info["sigma_s"],
            "cx_sel_session": sel["cx_sel"].astype(int).tolist()}


def one_trial_session(args):
    """Only the hier+session treatment (added to an existing validation run with the
    same seeds, stage --add-session)."""
    case, seed, thr_s, thr_c = args
    d = make_data(case, seed)
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    kw = dict(winding=d.truth["winding"], RM_init=R, i_ref=I_REF)
    fits = {}
    out = _trial_session(d, dec, d.nu_GHz < SPLIT_GHZ, thr_s, thr_c, kw, fits)
    f = fits["hier+session"][0]
    out["hier+session"] = {"q": f.dchi_topo_deg, "err": f.dchi_topo_err_deg, "chi2_red": f.chi2_red,
                           "tau_deg": None}
    return out


def add_session(case, n, procs, cache):
    """Run hier+session on the seeds of an existing rmvar63_case<k>.json and merge."""
    t0 = time.time()
    path = os.path.join(cache, f"rmvar63_case{case}.json")
    res = json.load(open(path))
    th = res["thresholds"]
    jobs = [(case, res["seed0"] + k, th["thr_session"], th["thr_cx"]) for k in range(res["n"])]
    with Pool(procs) as pool:
        rows = pool.map(one_trial_session, jobs)
    res["treatments"].update(summarise(rows, res["truth_deg"], ["hier+session"]))
    for key in ("time_session_s", "sigma_s", "cx_sel_session"):
        res[key] = [r[key] for r in rows]
    json.dump(res, open(path, "w"))
    print(f"[rmvar63 add-session {case}] {time.time()-t0:.0f} s")


def _trial63_to_file(args):
    *a, path = args
    out = one_trial63(tuple(a))
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    return path


def summarise(rows, truth, treatments):
    res = {}
    for t in treatments:
        q = np.array([r[t]["q"] for r in rows]); e = np.array([r[t]["err"] for r in rows])
        pull = (q - truth) / e
        c2 = np.array([r[t]["chi2_red"] for r in rows])
        n = len(q)
        c68 = float(np.mean(np.abs(pull) < 1.0)); c95 = float(np.mean(np.abs(pull) < 1.96))
        res[t] = {"q": q.tolist(), "err": e.tolist(), "pull": pull.tolist(),
                  "bias": float(q.mean() - truth), "bias_err": float(q.std(ddof=1) / np.sqrt(n)),
                  "scatter": float(q.std(ddof=1)), "err_mean": float(e.mean()),
                  "pull_rms": float(np.sqrt(np.mean(pull ** 2))),
                  "pull_rms_err": float(np.sqrt(np.mean(pull ** 2)) / np.sqrt(2 * n)),
                  "coverage68": c68, "coverage68_err": float(np.sqrt(c68 * (1 - c68) / n)),
                  "coverage95": c95, "coverage95_err": float(np.sqrt(c95 * (1 - c95) / n)),
                  "chi2_red_median": float(np.median(c2))}
        print(f"  {t:17s} bias {res[t]['bias']:+.4f}+/-{res[t]['bias_err']:.4f}  scatter {res[t]['scatter']:.4f}  "
              f"reported {e.mean():.4f}  pull rms {res[t]['pull_rms']:.2f}  cov68 {c68:.2f}  cov95 {c95:.2f}  "
              f"chi2/dof {np.median(c2):.3f}")
    return res


def main63(case, n, procs, cache):
    t0 = time.time()
    th = json.load(open(os.path.join(cache, "rmvar_threshold.json")))
    # every trial is written to caches/B1608+656/rmvar63_trials/ as it finishes, so that an
    # interrupted run resumes where it stopped (rerun the same command)
    tdir = os.path.join(cache, "rmvar63_trials"); os.makedirs(tdir, exist_ok=True)
    tpath = lambda k: os.path.join(tdir, f"case{case}_{k:03d}.json")
    todo = [(case, SEED_VAL + 1000 * case + k, th["thr_session"], th["thr_cx"], tpath(k))
            for k in range(n) if not os.path.exists(tpath(k))]
    print(f"case {case}: {n - len(todo)} of {n} trials cached, {len(todo)} to run", flush=True)
    with Pool(procs) as pool:
        for _ in pool.imap_unordered(_trial63_to_file, todo):
            pass
    rows = [json.load(open(tpath(k))) for k in range(n)]
    truth = CHI_QUANTUM_DEG
    res = {"case": CASES[case][0], "inject": CASES[case][1], "n": n, "truth_deg": truth,
           "seed0": SEED_VAL + 1000 * case, "thresholds": th,
           "sigma_t_est": [r["sigma_t"] for r in rows], "frac_flagged": [r["frac_flagged"] for r in rows],
           "frac_session": [r["frac_session"] for r in rows], "frac_cx": [r["frac_cx"] for r in rows],
           "session_sel": [r["session_sel"] for r in rows], "cx_sel": [r["cx_sel"] for r in rows],
           "truth_intra_dRM": [r["truth_intra_dRM"] for r in rows],
           "truth_cx_dRM": [r["truth_cx_dRM"] for r in rows],
           "n_extra_param": [r["n_extra_param"] for r in rows], "bcd_cycles": [r["bcd_cycles"] for r in rows],
           "time_bcd_s": [r["time_bcd_s"] for r in rows],
           "time_session_s": [r["time_session_s"] for r in rows], "sigma_s": [r["sigma_s"] for r in rows],
           "cx_sel_session": [r["cx_sel_session"] for r in rows]}
    print(f"case {case} ({CASES[case][0]}): selected session {np.mean(res['frac_session']):.3f}, "
          f"second component {np.mean(res['frac_cx']):.3f} of image-epochs")
    res["treatments"] = summarise(rows, truth, TREATMENTS63)
    res["tau_deg"] = {"hier+epoch": [r["hier+epoch"]["tau_deg"] for r in rows]}
    res["n_reselect"] = [r["n_reselect"] for r in rows]
    json.dump(res, open(os.path.join(cache, f"rmvar63_case{case}.json"), "w"))
    print(f"[rmvar63 {case}] {time.time()-t0:.0f} s")


def one_trial(args):
    case, seed = args
    kw = CASES[case][1]
    d = generate(MockConfig(system=SYS, bands=BANDS, n_epochs=12, epoch_spacing_days=45.0,
                            anomaly_coefficient=1.0, winding_override=(1, 0, 1, 0),
                            sigma_pol_frac=1.5e-4, seed=seed, **kw))
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    out = {"sigma_t": [im["sigma_t"] for im in dec["images"]],
           "frac_flagged": float(np.mean([im["frac_flagged"] for im in dec["images"]]))}
    for t in TREATMENTS:
        if t == "hier+epoch":
            f, tau = fit_with_epoch_offsets(d, dec, "M1", winding=d.truth["winding"], RM_init=R,
                                            i_ref=I_REF, return_tau=True)
            out["tau_deg"] = tau.tolist()
        else:
            d2, prior = propagate(d, dec, t)
            f = fit_joint(d2, "M1", winding=d.truth["winding"], RM_init=R, i_ref=I_REF,
                          rm_jitter_sigma=prior)
        # signed estimate: with the injected winding labels and reference image B
        # the fit returns +Delta Theta_topo for the injected signal
        q = f.dchi_topo_deg; e = f.dchi_topo_err_deg
        out[t] = {"q": q, "err": e, "chi2_red": f.chi2_red}
    return out


def main(case, n, procs, cache):
    t0 = time.time()
    with Pool(procs) as pool:
        rows = pool.map(one_trial, [(case, 610000 + 1000 * case + k) for k in range(n)])
    truth = CHI_QUANTUM_DEG
    res = {"case": CASES[case][0], "inject": CASES[case][1], "n": n, "truth_deg": truth,
           "sigma_t_est": np.array([r["sigma_t"] for r in rows]).tolist(),
           "frac_flagged": [r["frac_flagged"] for r in rows],
           "tau_deg": [r["tau_deg"] for r in rows], "treatments": {}}
    print(f"case {case} ({CASES[case][0]}): median recovered sigma_t "
          f"{np.median(res['sigma_t_est']):.1f} rad/m^2; mean flagged fraction "
          f"{np.mean(res['frac_flagged']):.2f}")
    for t in TREATMENTS:
        q = np.array([r[t]["q"] for r in rows]); e = np.array([r[t]["err"] for r in rows])
        pull = (q - truth) / e
        c2 = np.array([r[t]["chi2_red"] for r in rows])
        res["treatments"][t] = {"q": q.tolist(), "err": e.tolist(), "pull": pull.tolist(),
                                "bias": float(q.mean() - truth), "scatter": float(q.std(ddof=1)),
                                "err_mean": float(e.mean()), "pull_rms": float(np.sqrt(np.mean(pull ** 2))),
                                "coverage68": float(np.mean(np.abs(pull) < 1.0)),
                                "chi2_red_median": float(np.median(c2))}
        print(f"  {t:13s} bias {q.mean()-truth:+.4f}  scatter {q.std(ddof=1):.4f}  reported {e.mean():.4f}  "
              f"pull rms {np.sqrt(np.mean(pull**2)):.2f}  68% coverage {np.mean(np.abs(pull)<1):.2f}  "
              f"chi2/dof {np.median(c2):.2f}")
    with open(os.path.join(cache, f"rmvar_case{case}.json"), "w") as fh:
        json.dump(res, fh)
    print(f"[rmvar {case}] {time.time()-t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--v6", action="store_true")
    ap.add_argument("--add-session", action="store_true")
    a = ap.parse_args()
    a.cache = b1608_cache(a.cache)               # "cache" -> caches/B1608+656, "cache_2def" -> its sub-folder
    os.makedirs(a.cache, exist_ok=True)
    if a.calibrate:
        calibrate(a.n, a.procs, a.cache)
    elif a.add_session:
        add_session(a.case, a.n, a.procs, a.cache)
    elif a.v6:
        main(a.case, a.n, a.procs, a.cache)
    else:
        main63(a.case, a.n, a.procs, a.cache)
