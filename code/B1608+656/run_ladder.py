#!/usr/bin/env python3
"""
run_ladder.py
=============

The cumulative nuisance ladder of the quad analysis, run in chunks of rungs so that
each call stays short, cached per rung, and merged into the figure inputs.

    python run_ladder.py --rungs 0:4      # rungs N1 N2 N3 A3
    python run_ladder.py --rungs 4:7      # A4 A2 A1
    python run_ladder.py --rungs 7:10     # C3 C1 C2
    python run_ladder.py --rungs 9:11     # C2 and C2t only (version 6.2 refresh)
    python run_ladder.py --merge          # records fig07 inputs for make_figures.py

Configuration: 24 epochs at 45 d cadence, 22 channels from 2 to 18 GHz, fractional
precision 1.5e-4 per channel, injected E/N = 1 on {AC}|{BD}, 96 trials per rung.
Runtime: about 55 s per rung on one core.

Version 6.2: the C2 rung uses the static per-image offsets of the Stokes-map table
(micro_scenarios_v62.json; ordered two-component source, sigma = 1 pc, f_star 0.2,
0.3 Msun, 600 km/s), and a rung C2t replaces them by the tangled
(p_obs/p_loc = 0.2) source of the same size. Earlier versions used the withdrawn
reweighting amplitude 6.9e-3 for C2.
"""
import argparse, json, os
from dataclasses import replace
import _unified_path  # noqa: F401
from paths import b1608_cache
import numpy as np
from quad_fit import delta_chi2_significance, fit_joint, rm_synthesis
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG
from quad_nuisances import ladder_configs
from quad_systems import BandSpec, TARGET, get_system

SYS = get_system(TARGET); I_REF = SYS.image_names().index(SYS.ref_image)
BANDS_MC = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
            BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]
CFG = MockConfig(system=SYS, bands=BANDS_MC, n_epochs=24, epoch_spacing_days=45.0,
                 anomaly_coefficient=1.0, winding_override=(1, 0, 1, 0), sigma_pol_frac=1.5e-4,
                 pa_drift_correlation_days=120.0, seed=20260821)


def run(lo, hi, n_trial, cache):
    os.makedirs(os.path.join(cache, "ladder"), exist_ok=True)
    cfgs = ladder_configs()
    for j in range(lo, hi):
        key, name, family, overrides = cfgs[j]
        q, s = [], []
        for k in range(n_trial):
            d = generate(replace(CFG, seed=310000 + 1000 * j + k, **overrides))
            _, _, R, _ = rm_synthesis(d)
            f0 = fit_joint(d, "M0", RM_init=R, i_ref=I_REF)
            f1 = fit_joint(d, "M1", winding=d.truth["winding"], RM_init=R, i_ref=I_REF)
            q.append(f1.dchi_topo_deg); s.append(delta_chi2_significance(f0.chi2, f1.chi2, 1))
        q = np.array(q)
        rec = {"key": key, "name": name, "family": family, "label": f"{key}  {name}",
               "dchi_topo_mean_deg": float(q.mean()), "dchi_topo_std_deg": float(q.std(ddof=1)),
               "bias_deg": float(q.mean() - CHI_QUANTUM_DEG),
               "significance_median": float(np.median(s)), "dchi_topo_samples": q.tolist()}
        json.dump(rec, open(os.path.join(cache, "ladder", f"{j:02d}_{key}.json"), "w"))
        print(f"  {key}: {q.mean():+.4f} +/- {q.std(ddof=1):.4f} deg, median {np.median(s):.1f} sigma")


def merge(cache):
    """Print the closure test of every rung (the figure is panel (a) of B1608_fig07_nuisance_budget,
    drawn by make_fig_nuisance_unified.py from the same files)."""
    files = sorted(os.listdir(os.path.join(cache, "ladder")))
    rows = [json.load(open(os.path.join(cache, "ladder", f))) for f in files]
    for r in rows:
        q = np.array(r["dchi_topo_samples"])
        print(f"  {r['key']:4s} mean {q.mean():+.4f}  median {np.median(q):+.4f}  sd {q.std(ddof=1):.4f} deg "
              f"(injected {CHI_QUANTUM_DEG:.4f}, n = {q.size})")
    print(f"merged {len(rows)} rungs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="0:11"); ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--cache", default="cache"); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    a.cache = b1608_cache(a.cache)               # "cache" -> caches/B1608+656, "cache_2def" -> its sub-folder
    if a.merge:
        merge(a.cache)
    else:
        lo, hi = map(int, a.rungs.split(":")); run(lo, hi, a.n, a.cache)
