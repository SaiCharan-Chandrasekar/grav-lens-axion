"""
run_size_bounds.py  (gravlensax)
============================================
Bounds on the source-plane size of the emitting region of both lensed sources, with one stated
profile convention (per-axis width sigma of a circular Gaussian; see unified_constants), separated
by what they constrain and at which frequency:

  total   lower bound on the TOTAL-intensity component from its total flux, magnification and a
          brightness-temperature ceiling (intrinsic T_b = 4.1e10 K, the MOJAVE median, or the
          inverse-Compton limit 1e12 K; Doppler factor 1 or 10).
  pol     the weaker, conditional lower bound on a compact POLARIZED sub-component from the
          polarized flux alone (polarized surface brightness <= total surface brightness).
  vlbi    upper bounds from images reported as unresolved, along each eigen-direction of the
          image Jacobian, for a deconvolved FWHM below half the restoring beam (a conservative
          reading of "unresolved"; no fitted sizes are published). These apply to total intensity
          at the VLBI frequency; a source is generally smaller at higher frequency.

The figure of 0.08 pc quoted for CLASS B1608+656 by Spingola & Barnacka (2020) is the precision of
the source CENTROID (9 microarcsec, their Table 6), i.e. a localisation, not a size; it is not used.

USAGE   python run_size_bounds.py     -> caches/common/size_bounds.json, printed table      RUNTIME < 2 s
"""
import json
import os

import numpy as np

import unified_constants as UC
from paths import CACHE_COMMON, CACHE_B1608, CACHE_B1608_2DEF

TB = [(4.1e10, 1.0), (4.1e10, 10.0), (1e12, 1.0), (1e12, 10.0)]


def b1152():
    zs = 1.019; mu_A = 3.07; kap = 0.337
    eig = {"tangential": abs(1 - 2 * kap), "radial": 1.0}
    out = {"lens": "B1152+199", "image": "A", "mu": mu_A, "convention": "per-axis Gaussian width sigma (pc)"}
    out["total"] = [{"T_b": t, "doppler": d, "flux_mJy": 33.95, "nu_GHz": 8.4,
                     "source": "VLBI core of image A (Zhang et al. 2022, Table 3)",
                     "sigma_min_pc": UC.sigma_min_tb_pc(33.95, 8.4, zs, T_b_K=t, magnification=mu_A, doppler=d)}
                    for t, d in TB]
    out["pol"] = [{"T_b": t, "doppler": d, "flux_mJy": 1.241, "nu_GHz": 4.107,
                   "sigma_min_pc": UC.sigma_min_tb_pc(1.241, 4.107, zs, T_b_K=t, magnification=mu_A, doppler=d)}
                  for t, d in TB]
    beam = float(np.sqrt(2.1 * 0.7))
    out["vlbi"] = {"nu_GHz": 8.4, "beam_mas": [2.1, 0.7], "criterion": "deconvolved FWHM < beam/2 (core size not reported)",
                   **{f"sigma_max_{k}_pc": UC.sigma_max_unresolved_pc(beam / 2, v, zs) for k, v in eig.items()}}
    return out


def b1608(lm_path, label):
    zs = 1.394
    lm = json.load(open(lm_path))
    imgs = {d["image"]: d for d in lm["images"]}
    mu_tot = float(sum(abs(d["mu"]) for d in lm["images"]))
    out = {"lens": "B1608+656", "macro_model": label, "mu_total": mu_tot,
           "convention": "per-axis Gaussian width sigma (pc)"}
    out["total"] = [{"T_b": t, "doppler": d, "flux_mJy": 49.7, "nu_GHz": 8.46,
                     "source": "sum of the four images (Fassnacht et al. 2002)",
                     "sigma_min_pc": UC.sigma_min_tb_pc(49.7, 8.46, zs, T_b_K=t, magnification=mu_tot, doppler=d)}
                    for t, d in TB]
    out["total_1p7GHz"] = [{"T_b": t, "doppler": d, "flux_mJy": 40.0, "nu_GHz": 1.65,
                            "sigma_min_pc": UC.sigma_min_tb_pc(40.0, 1.65, zs, T_b_K=t, magnification=mu_tot, doppler=d)}
                           for t, d in TB]
    out["pol"] = [{"T_b": t, "doppler": d, "flux_mJy": 0.0076 * 49.7, "nu_GHz": 8.46,
                   "sigma_min_pc": UC.sigma_min_tb_pc(0.0076 * 49.7, 8.46, zs, T_b_K=t, magnification=mu_tot, doppler=d)}
                  for t, d in TB]
    beam = float(np.sqrt(5.3 * 4.8))
    v = {}
    for im, d in imgs.items():
        a = sorted([abs(1 - d["kappa"] - d["gamma"]), abs(1 - d["kappa"] + d["gamma"])])
        v[im] = {"sigma_max_strong_axis_pc": UC.sigma_max_unresolved_pc(beam / 2, a[0], zs),
                 "sigma_max_weak_axis_pc": UC.sigma_max_unresolved_pc(beam / 2, a[1], zs)}
    out["vlbi"] = {"nu_GHz": 1.65, "beam_mas": [5.3, 4.8], "criterion": "deconvolved FWHM < beam/2; "
                   "images B, C, D reported unresolved, A possibly extended (Spingola & Barnacka 2020)", "per_image": v}
    out["SB20_note"] = "0.08 pc = 9 microarcsec centroid precision (localisation), not a size"
    return out


def main():
    res = {"B1152+199": b1152(),
           "B1608+656": b1608(os.path.join(CACHE_B1608_2DEF, "micro_lensmodel.json"), "two-deflector"),
           "B1608+656_SIS": b1608(os.path.join(CACHE_B1608, "micro_lensmodel.json"), "SIS+shear (v1.2)")}
    os.makedirs(CACHE_COMMON, exist_ok=True)
    json.dump(res, open(os.path.join(CACHE_COMMON, "size_bounds.json"), "w"), indent=1)
    for k, r in res.items():
        print(f"== {k}" + (f"  (mu_total = {r['mu_total']:.1f})" if "mu_total" in r else ""))
        for key in ("total", "total_1p7GHz", "pol"):
            if key in r:
                print(f"  {key:13s}" + "  ".join(f"[{e['T_b']:.1e} K, d={e['doppler']:g}] {e['sigma_min_pc']:.4f}" for e in r[key]))
        vv = r["vlbi"]
        if "per_image" in vv:
            print("  vlbi max    " + "  ".join(f"{im}: {x['sigma_max_strong_axis_pc']:.3f}/{x['sigma_max_weak_axis_pc']:.3f}"
                                         for im, x in vv["per_image"].items()) + "  (strong/weak axis)")
        else:
            print(f"  vlbi max    tangential {vv['sigma_max_tangential_pc']:.3f}, radial {vv['sigma_max_radial_pc']:.3f}")
    return res


if __name__ == "__main__":
    main()
