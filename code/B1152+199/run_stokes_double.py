#!/usr/bin/env python3
"""
run_stokes_double.py  (double-lens codebase, revision 4)
========================================================

Stokes-map microlensing of CLASS B1152+199, with the common calculation of the quad
analysis (B1608+656, version 6.2): the same intrinsic I, Q, U source is convolved with the
magnification map of each image (microlens_stokes.py, copied from the quad codebase) and the
net polarization angle is formed from the full complex sum, without expansion.

Macro model (singular isothermal sphere, no external shear): image A kappa = gamma = 0.337
(mu = 3.07), image B kappa = gamma = 0.97 (mu = -1.06). The shear eigen-axes of the two images
are parallel (both images lie on one line through the lens), so one intrinsic source has the
SAME orientation phi relative to the shear in A and in B; in B1608+656 it differs per image.
The observable is the differential offset delta(Delta Theta) = delta Theta_A - delta Theta_B;
the star fields of the two images are independent, so its rms is the quadrature sum.

Stages (each writes JSON under caches/B1152+199/ for make_figures.py figures 9 and 10; the maps go to
caches/B1152+199/stokes_maps/, 40 float32 files, 21 MB compressed, shipped so later stages rerun without
the ~23 min map stage):
    maps        magnification maps of A and B by inverse ray shooting for f_star = 0.1, 0.2,
                0.3 (population prior of the quad analysis) and 1 (upper bracket used in
                revision 3), kappa_star = f_star kappa; "fine" (48 R_E, 768^2, pixel
                0.0625 R_E) and "wide" (192 R_E, 768^2, pixel 0.25 R_E); 4 realizations at
                f_star = 0.2, 2 at the others: 40 maps.            (measured 23 min, 2 cores)
    fo          exact first-order (Parseval) rms and the scalar prescription for every
                ordered shape and orientation, and tangled fields, at unit structure scale
                and kappa_star = 1 (both scale out exactly).       caches/B1152+199/stokes_fo_double.json
    stats       per map and source configuration: instantaneous rms of delta Theta over
                source positions, track averages, the zero-rotation control (uniform angle)
                and the dilution check (unpolarized halo).         caches/B1152+199/stokes_stats_double.json
    faraday     ordered intrinsic polarization behind a Faraday screen that varies across the
                source, fitted per image over the 2-8 GHz band of the 2022 data.
                                                                   caches/B1152+199/stokes_faraday_double.json
    table       per-family differential offsets against the polarized-component size in pc,
                with the per-family calibration C_F = map / first order, for f_star, M and
                orientation.                                       caches/B1152+199/stokes_table_double.json
    crosscheck  (a) the engine against the quad v6.2 reference numbers (G, first-order to
                scalar ratios); (b) against the revision-3 numba maps of this codebase at
                f_star = 0.3 and 1 (flux rms and angle rms of the same sources).
                                                                   caches/B1152+199/stokes_crosscheck_double.json

Usage
    python run_stokes_double.py --stage maps [--procs 2]
    python run_stokes_double.py --stage fo
    python run_stokes_double.py --stage stats [--procs 2]
    python run_stokes_double.py --stage faraday
    python run_stokes_double.py --stage table
    python run_stokes_double.py --stage crosscheck
Options: --procs worker processes (default 2).

Requirements: numpy, scipy; microlens_stokes.py, microlensing.py (Einstein radius),
microlensing_rayshoot.py (crosscheck only). Hardware: 2 cores, < 3 GB memory. Workers set
the BLAS thread count to 1.
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
from multiprocessing import Pool

import numpy as np

import _unified_path  # noqa: F401
from microlens_stokes import MagMap, magnification_map

from paths import CACHE_B1152

CACHE = CACHE_B1152
MAPDIR = os.path.join(CACHE, "stokes_maps")      # raw magnification maps (not shipped; stage maps)

LENS = {"A": {"kappa": 0.337, "gamma": 0.337}, "B": {"kappa": 0.97, "gamma": 0.97}}
IMAGES = ["A", "B"]
FSTARS = [0.1, 0.2, 0.3, 1.0]
N_REAL = {0.1: 2, 0.2: 4, 0.3: 2, 1.0: 2}
SCALES = {"fine": {"W": 48.0, "N": 768, "max_ray_step": 0.2, "node_step": 2.0},
          "wide": {"W": 192.0, "N": 768, "max_ray_step": 0.5, "node_step": 4.0}}
TRACK_L = [0.016, 0.05, 0.1, 0.2, 0.4, 0.74, 1.6]      # R_E; 0.016 = 80 d, 0.74 = 10 yr at 600 km/s
PHIS = [0.0, 45.0, 90.0, 135.0]                        # relative to the a1 (tangential) axis
# grid of the quad analysis
TWO_SHAPES = [(dr, q, dth) for dr in (2.5, 5.0, 10.0) for q in (1.0, 0.3) for dth in (30.0, 90.0)]
GRAD_SHAPES = [0.35, 1.0]
TANGLED_RATIOS = [2.5, 6.0, 16.0]                      # sigma / ell_c
SIGMAS = {"fine": [0.25, 0.5, 1.0, 2.0], "wide": [2.0, 4.0, 8.0]}
ELLS = {"fine": [0.25, 0.5], "wide": [1.0, 2.0]}       # >= 4 map pixels per coherence length
N_TANGLED_PER_MAP = 3


# ----------------------------------------------------------------------------
# maps
# ----------------------------------------------------------------------------
def map_path(img, fs, scale, k):
    return os.path.join(MAPDIR, f"{img}_{fs:.1f}_{scale}_{k}.npz")


def load_map(path) -> MagMap:
    z = np.load(path, allow_pickle=True)
    meta = z["meta"].item()
    return MagMap(m=z["m"].astype(np.float64), W=float(meta["W"]), kappa=meta["kappa"],
                  gamma=meta["gamma"], kappa_star=meta["kappa_star"],
                  n_rays_per_pixel=meta["rpp"], n_stars=meta["n_stars"], meta=meta)


def _tile(kappa, gamma, kappa_star, sc, near=16.0, budget=2.5e7):
    """Largest tile (theta_E) for which rays per tile x near stars stays below budget, so
    that the temporary deflection arrays stay below ~1 GB per worker."""
    a1, a2 = abs(1 - kappa - gamma), abs(1 - kappa + gamma)
    pix = sc["W"] / sc["N"]; n_lin = np.sqrt(30.0)
    dx1 = min(pix / (a1 * n_lin), sc["max_ray_step"]); dx2 = min(pix / (a2 * n_lin), sc["max_ray_step"])
    for t in (16.0, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0):
        if t * t / (dx1 * dx2) * (t + 2 * near) ** 2 * kappa_star / np.pi <= budget:
            return t
    return 2.0


def _one_map(args):
    img, fs, scale, k, seed = args
    path = map_path(img, fs, scale, k)
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    sc = SCALES[scale]; ka, ga = LENS[img]["kappa"], LENS[img]["gamma"]
    tile = _tile(ka, ga, fs * ka, sc)
    mm = magnification_map(ka, ga, fs * ka, W=sc["W"], N=sc["N"], rng=np.random.default_rng(seed),
                           max_ray_step=sc["max_ray_step"], node_step=sc["node_step"], tile=tile)
    meta = {"W": mm.W, "kappa": ka, "gamma": ga, "kappa_star": mm.kappa_star,
            "rpp": mm.n_rays_per_pixel, "n_stars": mm.n_stars, "image": img, "fstar": fs,
            "scale": scale, "k": k, "seed": seed, "mean": float(mm.m.mean()), "tile": tile}
    np.savez_compressed(path, m=mm.m.astype(np.float32), meta=meta)
    return path, time.time() - t0


def stage_maps(procs):
    os.makedirs(MAPDIR, exist_ok=True)
    jobs = []
    for i, img in enumerate(IMAGES):
        for fs in FSTARS:
            for scale in SCALES:
                for k in range(N_REAL[fs]):
                    seed = 1152000 + 10000 * i + 1000 * int(round(10 * fs)) + 100 * (scale == "wide") + k
                    jobs.append((img, fs, scale, k, seed))
    jobs.sort(key=lambda j: (-j[1], j[2] != "fine"))          # densest star fields first
    t0 = time.time()
    with Pool(procs) as pool:
        for path, dt in pool.imap_unordered(_one_map, jobs):
            print(f"  {os.path.basename(path)}  {dt:6.1f} s   (elapsed {time.time()-t0:6.0f} s)", flush=True)
    print(f"[maps] {len(jobs)} maps, {time.time()-t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["maps", "fo", "stats", "faraday", "table", "crosscheck"])
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "maps":
        stage_maps(a.procs)
    else:
        import run_stokes_double_stages as S
        getattr(S, "stage_" + a.stage)(a.procs) if a.stage == "stats" else getattr(S, "stage_" + a.stage)()
