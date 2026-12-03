#!/usr/bin/env python3
"""
run_stats.py
============

Full posterior sampling and Wilks model comparison for the three nested models

    M0  no achromatic per-image offset
    M1  one amplitude Delta Theta_topo on a fixed admissible winding pattern
    M2  three free per-image achromatic offsets (reference image fixed)

Stage "posterior": fit all three models to the headline data set and sample M2
with emcee (M1 is sampled by run_quad.py). Stage "wilks": Monte Carlo calibration
of Wilks' theorem, i.e. whether

    Delta chi^2 (M0 -> M1) ~ chi^2_1,   (M1 -> M2) ~ chi^2_2,   (M0 -> M2) ~ chi^2_3

under the null hypothesis, which is what licenses converting Delta chi^2 into a
significance. Everything is cached under caches/B1608+656/ for make_figures.py.

    python run_stats.py --stage posterior
    python run_stats.py --stage wilks --n 200

Requirements: numpy, scipy, emcee. Runtime: posterior about 2 min, Wilks about
1 min per 100 trials on one core.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import b1608_cache

import argparse
import json
import os
import pickle
import time

import numpy as np
from scipy.stats import chi2 as chi2_dist, kstest

from quad_fit import fit_joint, rm_synthesis, run_mcmc
from quad_mock import MockConfig, generate
from quad_systems import BandSpec, TARGET, get_system

SYS = get_system(TARGET)
I_REF = SYS.image_names().index(SYS.ref_image)
BANDS = [BandSpec("S", 3.0, 2000.0, 8), BandSpec("C", 6.0, 4000.0, 12),
         BandSpec("X", 10.0, 4000.0, 12), BandSpec("Ku", 15.0, 6000.0, 12)]
BANDS_MC = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
            BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]
PATTERN = (1, 0, 1, 0)


def headline_config(seed=20260821, **kw):
    """The estimator-demonstration data set of run_quad.py."""
    base = dict(system=SYS, bands=BANDS, n_epochs=36, epoch_spacing_days=45.0,
                anomaly_coefficient=1.0, winding_override=PATTERN, sigma_pol_frac=1.5e-4,
                pa_drift_rate_deg_per_day=0.05, pa_drift_correlation_days=120.0,
                use_microlensing=False, use_delay_error=True, seed=seed)
    base.update(kw)
    return MockConfig(**base)


def stage_posterior(cache, n_steps):
    """Full posterior of M1 and M2, with per-epoch RM terms (sigma_t = 10 rad/m^2),
    on the Monte Carlo-sized data set: 16 epochs, 22 channels, injected E/N = 1 on
    the pattern {AC}|{BD}. The per-epoch terms are required for Wilks to hold."""
    t0 = time.time()
    d = generate(MockConfig(system=SYS, bands=BANDS_MC, n_epochs=16, epoch_spacing_days=45.0,
                            anomaly_coefficient=1.0, winding_override=PATTERN,
                            sigma_pol_frac=1.5e-4, pa_drift_rate_deg_per_day=0.05,
                            pa_drift_correlation_days=120.0, use_delay_error=True,
                            RM_time_jitter_rad_m2=10.0, seed=20260821))
    _, _, R, _ = rm_synthesis(d)
    kw = dict(RM_init=R, i_ref=I_REF, rm_jitter_sigma=10.0)
    fits = {"M0": fit_joint(d, "M0", **kw),
            "M1": fit_joint(d, "M1", winding=d.truth["winding"], **kw),
            "M2": fit_joint(d, "M2", **kw)}
    rows = {m: {"chi2": f.chi2, "n_param": f.n_param, "n_data": f.n_data, "aic": f.aic,
                "bic": f.bic, "chi2_red": f.chi2_red} for m, f in fits.items()}
    for m, r in rows.items():
        print(f"  {m}: chi2 {r['chi2']:.1f}  red {r['chi2_red']:.3f}  k {r['n_param']}  "
              f"AIC {r['aic']:.1f}  BIC {r['bic']:.1f}")
    comp = {}
    for a, b, dof in (("M0", "M1", 1), ("M1", "M2", 2), ("M0", "M2", 3)):
        dc = fits[a].chi2 - fits[b].chi2
        comp[f"{a}->{b}"] = {"delta_chi2": dc, "dof": dof, "p": float(chi2_dist.sf(max(dc, 0), dof))}
        print(f"  {a} -> {b}: Delta chi2 = {dc:.2f} ({dof} dof), p = {comp[f'{a}->{b}']['p']:.3g}")
    ch2, s2 = run_mcmc(d, fits["M2"], n_steps=n_steps, n_burn=n_steps // 3, seed=7)
    ch1, s1 = run_mcmc(d, fits["M1"], n_steps=n_steps, n_burn=n_steps // 3, seed=8)
    off = ch2[:, fits["M2"].layout.slices["dchi_free"]]
    amp = ch1[:, fits["M1"].layout.slices["dchi_topo"]].ravel()
    print(f"  M2 posterior offsets (A-B, C-B, D-B): {off.mean(0).round(4)} +/- {off.std(0).round(4)}"
          f"  acceptance {np.mean(s2.acceptance_fraction):.3f}")
    print(f"  least squares: M1 {fits['M1'].dchi_topo_deg:.4f} +/- {fits['M1'].dchi_topo_err_deg:.4f}; "
          f"M2 offset errors {np.sqrt(np.diag(fits['M2'].cov[fits['M2'].layout.slices['dchi_free'], fits['M2'].layout.slices['dchi_free']])).round(4)}")
    print(f"  autocorrelation: M1 max tau {np.nanmax(s1.tau):.0f}, M2 max tau {np.nanmax(s2.tau):.0f} "
          f"(steps after burn-in {n_steps - n_steps // 3})")
    lo, me, hi = np.percentile(amp, [16, 50, 84])
    print(f"  M1 posterior Delta Theta_topo = {me:.4f} +{hi-me:.4f} -{me-lo:.4f} deg"
          f"  acceptance {np.mean(s1.acceptance_fraction):.3f}")
    with open(os.path.join(cache, "stats_posterior.pkl"), "wb") as fh:
        pickle.dump({"fits": rows, "comparison": comp, "m2_offsets": off, "m1_amp": amp,
                     "m2_best": np.asarray(fits["M2"].get("dchi_free")),
                     "m2_cov": np.asarray(fits["M2"].cov[fits["M2"].layout.slices["dchi_free"],
                                                          fits["M2"].layout.slices["dchi_free"]]),
                     "truth_winding": np.asarray(d.truth["winding"]),
                     "truth_amp": d.truth["dchi_topo_deg"],
                     "tau_max": [float(np.nanmax(s1.tau)), float(np.nanmax(s2.tau))],
                     "lsq_m1": [fits["M1"].dchi_topo_deg, fits["M1"].dchi_topo_err_deg],
                     "acc": [float(np.mean(s1.acceptance_fraction)), float(np.mean(s2.acceptance_fraction))]}, fh)
    print(f"[posterior] {time.time() - t0:.0f} s")


def stage_wilks(cache, n, amplitude, jitter=10.0, model_jitter=True):
    """Null (or signal) Monte Carlo of the three nested Delta chi^2 statistics."""
    t0 = time.time()
    rec = {"M0->M1": [], "M1->M2": [], "M0->M2": []}
    red = []
    for k in range(n):
        d = generate(MockConfig(system=SYS, bands=BANDS_MC, n_epochs=16,
                                epoch_spacing_days=45.0, anomaly_coefficient=amplitude,
                                winding_override=PATTERN, sigma_pol_frac=1.5e-4,
                                pa_drift_rate_deg_per_day=0.05,
                                pa_drift_correlation_days=120.0, seed=830000 + k,
                                RM_time_jitter_rad_m2=jitter))
        _, _, R, _ = rm_synthesis(d)
        kw = dict(RM_init=R, i_ref=I_REF, rm_jitter_sigma=(jitter if (jitter and model_jitter) else None))
        c0 = fit_joint(d, "M0", **kw).chi2
        c1 = fit_joint(d, "M1", winding=d.truth["winding"] if amplitude else PATTERN, **kw).chi2
        f2 = fit_joint(d, "M2", **kw)
        c2 = f2.chi2
        red.append(f2.chi2_red)
        rec["M0->M1"].append(c0 - c1); rec["M1->M2"].append(c1 - c2); rec["M0->M2"].append(c0 - c2)
    out = {"n": n, "amplitude": amplitude, "jitter": jitter,
           "chi2_red_M2": red}
    red = np.array(red)
    print(f"  reduced chi2 of M2: median {np.median(red):.2f}")
    for key, dof in (("M0->M1", 1), ("M1->M2", 2), ("M0->M2", 3)):
        x = np.array(rec[key])
        xc = x / red                     # quasi-likelihood correction
        ksc = kstest(np.clip(xc, 0, None), chi2_dist(dof).cdf)
        print(f"     corrected by reduced chi2: mean {xc.mean():.2f}, KS p = {ksc.pvalue:.3f}, "
              f"above 95%: {np.mean(xc > chi2_dist.ppf(0.95, dof)):.3f}")
        ks = kstest(np.clip(x, 0, None), chi2_dist(dof).cdf)
        out[key] = {"values": x.tolist(), "dof": dof, "mean": float(x.mean()),
                    "ks_p": float(ks.pvalue), "frac_above_95": float(np.mean(x > chi2_dist.ppf(0.95, dof)))}
        print(f"  A = {amplitude}: {key}: mean {x.mean():.2f} (chi2_{dof} mean {dof}), "
              f"KS p = {ks.pvalue:.3f}, fraction above 95% point {np.mean(x > chi2_dist.ppf(0.95, dof)):.3f}")
    tag = ("null" if amplitude == 0 else "signal") + f"_jit{int(jitter)}" + ("_modelled" if model_jitter and jitter else "")
    with open(os.path.join(cache, f"stats_wilks_{tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[wilks {tag}] {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["posterior", "wilks"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--amplitude", type=float, default=0.0)
    ap.add_argument("--jitter", type=float, default=10.0)
    ap.add_argument("--no-model-jitter", action="store_true")
    a = ap.parse_args()
    a.cache = b1608_cache(a.cache)               # "cache" -> caches/B1608+656, "cache_2def" -> its sub-folder
    os.makedirs(a.cache, exist_ok=True)
    if a.stage == "posterior":
        stage_posterior(a.cache, a.steps)
    else:
        stage_wilks(a.cache, a.n, a.amplitude, a.jitter, not a.no_model_jitter)
