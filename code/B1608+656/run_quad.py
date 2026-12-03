#!/usr/bin/env python3
"""
run_quad.py
===========

End-to-end driver for the quad-lens topological-birefringence analysis.

    python run_quad.py [--fast] [--part all|main|mc]

Writes reports/B1608+656/summary*.json and the inputs of Figs. B1608_fig02b and B1608_fig07
(caches/B1608+656/plotargs/); the figures are drawn by make_figures.py.
Requirements: numpy, scipy, emcee; the modules of this folder and code/common.
Runtime / hardware: about 10 min (--fast) to an hour on one core of a laptop.

Stages
------
 0  rank the quad candidates against the five selection criteria
 1  enumerate the geometrically admissible string partitions for the target
 2  generate the joint four-image mock (Q, U per image, epoch and channel)
 3  RM synthesis initialisation
 4  joint fit of M0, M1 and M2
 5  partition scan (the geometric consistency test)
 6  nuisance ladder
 7  time-delay uncertainty Monte Carlo  <-- nuisance N3
 8  requirement scan
 9  emcee posterior
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from plotcache import Recorder
from paths import REPORTS_B1608
qp = Recorder()                 # caches/B1608+656/plotargs; figures are drawn by make_figures.py
from quad_fit import (delta_chi2_significance, fit_joint, model_QU,
                                   rm_synthesis, scan_partitions)
from dataclasses import replace

from quad_mock import MockConfig, generate
from quad_model import (CHI_QUANTUM_DEG, TYPE_NAMES, partition_catalogue)
from quad_nuisances import (requirement_scan, run_ladder)
from quad_systems import (CRITERION_LABELS, BandSpec, TARGET,
                                       evaluate_criteria, get_system, print_ranking,
                                       rank_catalogue)

# Observing setup assumed for the mock: VLA wideband receivers, channel-averaged
# to a manageable number of independent lambda^2 samples per band.
BANDS = [
    BandSpec("S", 3.0, 2000.0, 8, "VLA WIDAR S"),
    BandSpec("C", 6.0, 4000.0, 12, "VLA WIDAR C"),
    BandSpec("X", 10.0, 4000.0, 12, "VLA WIDAR X"),
    BandSpec("Ku", 15.0, 6000.0, 12, "VLA WIDAR Ku"),
]

# Coarser channel averaging for the Monte Carlo stages, where thousands of fits
# are run and the lambda^2 lever arm matters more than the channel count.
BANDS_MC = [
    BandSpec("S", 3.0, 2000.0, 4, "VLA WIDAR S"),
    BandSpec("C", 6.0, 4000.0, 6, "VLA WIDAR C"),
    BandSpec("X", 10.0, 4000.0, 6, "VLA WIDAR X"),
    BandSpec("Ku", 15.0, 6000.0, 6, "VLA WIDAR Ku"),
]

# Campaign design. The cadence must be faster than the intrinsic position-angle
# wander (otherwise chi_src(tau) is unmodellable), and the total span must be
# many microlensing decorrelation times (otherwise N2 does not average down).
N_EPOCH = 36
EPOCH_SPACING_DAYS = 45.0        # 36 x 45 d = 4.4 yr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=REPORTS_B1608)
    ap.add_argument("--fast", action="store_true", help="fewer Monte Carlo trials")
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--skip-ladder", action="store_true")
    ap.add_argument("--skip-req", action="store_true")
    ap.add_argument("--part", default="all", choices=["all", "main", "mc"],
                    help="main = stages 0-5 and 9; mc = stages 6-8")
    args = ap.parse_args()

    n_mc = 60 if args.fast else 120
    n_ladder = 12 if args.fast else 96
    n_req = 4 if args.fast else 12
    n_steps = 1500 if args.fast else 4000

    os.makedirs(args.outdir, exist_ok=True)
    qp.set_style()
    summary = {}
    t_start = time.time()

    # ---- stage 0: candidate ranking -----------------------------------------
    print("=" * 74)
    print("STAGE 0  quad-lens candidate ranking")
    print("=" * 74)
    rows = rank_catalogue()
    print_ranking(rows)
    summary["ranking"] = [{"name": r["name"], "score": r["score"],
                           "criteria": {k: v["pass"] for k, v in r["criteria"].items()}}
                          for r in rows]

    sysq = get_system(TARGET)
    print(f"\nTarget: {sysq.name}")
    for k, v in evaluate_criteria(sysq).items():
        print(f"  {k} {CRITERION_LABELS[k]:<30} {'PASS' if v['pass'] else 'fail'}  {v['note']}")

    # ---- stage 1: admissible string partitions ------------------------------
    print("\n" + "=" * 74)
    print("STAGE 1  geometrically admissible winding patterns")
    print("=" * 74)
    pos = sysq.positions()
    names = sysq.image_names()
    I_REF = names.index(sysq.ref_image)
    catalogue = partition_catalogue(pos, names)
    info = {r["bits"]: r for r in catalogue}
    admissible = [r["winding"] for r in catalogue if r["admissible"] and any(r["winding"])]
    for t in (0, 1, 2):
        sel = [r for r in catalogue if r["type"] == t]
        print(f"  {TYPE_NAMES[t]:<46} "
              f"{sum(r['admissible'] for r in sel)}/{len(sel)} admissible")
        for r in sel:
            print(f"      n = {r['bits']}  {r['label']:<12} "
                  f"{'admissible' if r['admissible'] else 'GEOMETRIC VETO'}")
    print(f"\n  {sum(r['admissible'] for r in catalogue)}/{len(catalogue)} partitions "
          f"realisable by a straight string projection (Cover: 7/8)")
    summary["partition_catalogue"] = [
        {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}
        for r in catalogue]

    dchi_true = CHI_QUANTUM_DEG
    if args.part != "mc":
        # ---- stage 2: joint mock ------------------------------------------------
        print("\n" + "=" * 74)
        print("STAGE 2  joint four-image mock")
        print("=" * 74)
        cfg = MockConfig(system=sysq, bands=BANDS,
                         n_epochs=N_EPOCH, epoch_spacing_days=EPOCH_SPACING_DAYS,
                         anomaly_coefficient=1.0,
                         phi_str_deg=35.0, b_str_arcsec=-0.55, winding_override=(1, 0, 1, 0), RM_time_jitter_rad_m2=0.0,
                         sigma_pol_frac=1.5e-4,
                         pa_drift_rate_deg_per_day=0.05,
                         pa_drift_correlation_days=120.0,
                         # Version 6.1: the legacy component-reweighting microlensing
                         # (MockConfig.use_microlensing, amplitude micro_sigma = 6.9e-3 from
                         # the withdrawn version-5 prescription) is switched OFF in the
                         # estimator demonstration. With it on, the six injected patterns
                         # were biased by up to 7 standard errors, and the cached version-5
                         # figures (made with an older, smaller amplitude) could not be
                         # reproduced. Microlensing is treated separately with the validated
                         # model (run_reach.py --stage floorcheck).
                         use_microlensing=False,
                         use_delay_error=True,
                         seed=args.seed)
        data = generate(cfg)
        winding = data.truth["winding"]
        dchi_true = data.truth["dchi_topo_deg"]
        print(f"  images        : {data.image_names}")
        print(f"  channels      : {data.n_chan} over {len(BANDS)} bands "
              f"({data.nu_GHz.min():.2f}-{data.nu_GHz.max():.2f} GHz)")
        print(f"  epochs        : {data.n_epoch}")
        print(f"  data points   : {data.n_data()} (Q and U)")
        print(f"  injected n_i  : {dict(zip(data.image_names, winding))}")
        print(f"  injected dchi: {dchi_true:.4f} deg  (A = {cfg.anomaly_coefficient})")

        qp.fig_geometry_partitions(sysq, catalogue,
                                   "fig02_geometry_partitions",
                                   truth_winding=winding)

        # ---- stage 3: RM synthesis ----------------------------------------------
        print("\n" + "=" * 74)
        print("STAGE 3  RM synthesis initialisation")
        print("=" * 74)
        phi, F_abs, RM_peak, rmsf = rm_synthesis(data)
        for nm, pk, tr in zip(data.image_names, RM_peak, data.truth["RM_rad_m2"]):
            print(f"  image {nm}: peak phi = {pk:+8.1f}   injected RM = {tr:+8.1f} rad/m^2")

        # ---- stage 4: joint fits ------------------------------------------------
        print("\n" + "=" * 74)
        print("STAGE 4  joint fits")
        print("=" * 74)
        fit_M0 = fit_joint(data, "M0", RM_init=RM_peak, i_ref=I_REF)
        fit_M1 = fit_joint(data, "M1", winding=winding, RM_init=RM_peak, i_ref=I_REF)
        fit_M2 = fit_joint(data, "M2", RM_init=RM_peak, i_ref=I_REF)
        for f in (fit_M0, fit_M1, fit_M2):
            print(f"  {f.model}: chi2 = {f.chi2:9.1f}  dof = {f.dof:6d}  "
                  f"chi2/dof = {f.chi2_red:6.3f}  BIC = {f.bic:9.1f}")
        sig_10 = delta_chi2_significance(fit_M0.chi2, fit_M1.chi2, 1)
        sig_12 = delta_chi2_significance(fit_M1.chi2, fit_M2.chi2, data.n_img - 2)
        print(f"\n  q_hat        = {fit_M1.dchi_topo_deg:.5f} +/- {fit_M1.dchi_topo_err_deg:.5f} deg"
              f"  (scaled err {fit_M1.dchi_topo_err_scaled_deg:.5f})   (injected {dchi_true:.5f})")
        print(f"  A_hat        = {fit_M1.dchi_topo_deg / CHI_QUANTUM_DEG:.3f} "
              f"+/- {fit_M1.dchi_topo_err_deg / CHI_QUANTUM_DEG:.3f}")
        print(f"  M1 over M0   : dchi2 = {fit_M0.chi2 - fit_M1.chi2:.1f}  -> {sig_10:.1f} sigma")
        print(f"  M2 over M1   : dchi2 = {fit_M1.chi2 - fit_M2.chi2:.1f}  -> {sig_12:.1f} sigma"
              "   (pattern consistent with a straight string if small)")
        print(f"  RM_i         = {np.round(fit_M1.get('RM'), 2)} "
              f"+/- {np.round(fit_M1.get_err('RM'), 2)} rad/m^2")
        print(f"  injected RM_i= {data.truth['RM_rad_m2']}")

        summary["fit"] = {
            "dchi_topo_hat_deg": fit_M1.dchi_topo_deg, "dchi_topo_err_deg": fit_M1.dchi_topo_err_deg, "dchi_topo_true_deg": dchi_true,
            "A_hat": fit_M1.dchi_topo_deg / CHI_QUANTUM_DEG,
            "significance_M1_over_M0": sig_10,
            "significance_M2_over_M1": sig_12,
            "chi2_red": {f.model: f.chi2_red for f in (fit_M0, fit_M1, fit_M2)},
            "RM_hat": fit_M1.get("RM").tolist(),
            "RM_true": data.truth["RM_rad_m2"].tolist(),
        }

        Qm, Um = model_QU(data, fit_M1)

        print("\n  figure 5 family, one panel set per admissible non-trivial partition:")
        fig05_rows = []
        for lab in admissible:
            bits = "".join(str(int(x)) for x in lab)
            d_inj = generate(replace(cfg, winding_override=lab))
            w_inj = d_inj.truth["winding"]          # canonicalised so that n_B = 0
            _, _, RM_i, _ = rm_synthesis(d_inj)
            g0 = fit_joint(d_inj, "M0", RM_init=RM_i, i_ref=I_REF)
            g1 = fit_joint(d_inj, "M1", winding=w_inj, RM_init=RM_i, i_ref=I_REF)
            fig05_rows.append({"bits": bits, "type": info[bits]["type"],
                               "label": info[bits]["label"],
                               "dchi_topo_deg": g1.dchi_topo_deg,
                               "dchi_topo_err_deg": g1.dchi_topo_err_deg,
                               "delta_chi2": g0.chi2 - g1.chi2})
            print(f"    n = {bits}  {info[bits]['label']:<12} Type {info[bits]['type']}  "
                  f"dchi_topo = {g1.dchi_topo_deg:+.4f} +/- {g1.dchi_topo_err_deg:.4f} deg, "
                  f"dchi2 = {g0.chi2 - g1.chi2:8.1f}")
        summary["fig05_family"] = fig05_rows

        # ---- stage 5: partition scan --------------------------------------------
        print("\n" + "=" * 74)
        print("STAGE 5  winding-pattern scan")
        print("=" * 74)
        all_patterns = [r["winding"] for r in catalogue if any(r["winding"])]
        scan_rows, _ = scan_partitions(data, all_patterns, RM_init=RM_peak, i_ref=I_REF)
        for r in scan_rows:
            bits = "".join(map(str, r["winding"]))
            tag = "" if info[bits]["admissible"] else "GEOMETRIC VETO"
            star = "  <-- injected" if tuple(r["winding"]) == tuple(winding) else ""
            print(f"  n = {bits}  Type {info[bits]['type']}  {info[bits]['label']:<12}"
                  f"  dchi2 = {r['delta_chi2']:8.1f}  dchi_topo = {r['dchi_topo_deg']:+.4f}"
                  f"  {r['significance']:5.1f} sigma  {tag}{star}")
        summary["partition_scan"] = [
            {"winding": list(r["winding"]), "delta_chi2": r["delta_chi2"],
             "dchi_topo_deg": r["dchi_topo_deg"], "significance": r["significance"]} for r in scan_rows]

    do_mc = args.part in ("all", "mc")
    do_main = args.part in ("all", "main")

    # ---- stage 6: nuisance ladder -------------------------------------------
    if do_mc and not args.skip_ladder:
      print("\n" + "=" * 74)
      print("STAGE 6  nuisance ladder")
      print("=" * 74)
      cfg_clean = MockConfig(system=sysq, bands=BANDS_MC, n_epochs=24,
                             epoch_spacing_days=EPOCH_SPACING_DAYS,
                             anomaly_coefficient=1.0, phi_str_deg=35.0,
                             b_str_arcsec=-0.55, winding_override=(1, 0, 1, 0), RM_time_jitter_rad_m2=0.0, sigma_pol_frac=1.5e-4,
                             pa_drift_correlation_days=120.0, seed=args.seed)
      ladder = run_ladder(cfg_clean, n_trial=n_ladder)
      for r in ladder:
          print(f"  {r['label']:<32} dchi_topo = {r['dchi_topo_mean_deg']:+.4f} "
                f"+/- {r['dchi_topo_std_deg']:.4f} deg   bias = {r['bias_deg']:+.4f}"
                f"   median {r['significance_median']:.1f} sigma")
      summary["ladder"] = [{k: v for k, v in r.items() if k != "dchi_topo_samples"} for r in ladder]


    if do_mc and not args.skip_req:
      # ---- stage 8: requirement scan ------------------------------------------
      cfg_n3 = MockConfig(system=sysq, bands=BANDS_MC, n_epochs=16,
                          epoch_spacing_days=EPOCH_SPACING_DAYS,
                          anomaly_coefficient=1.0, phi_str_deg=35.0, b_str_arcsec=-0.55,
                          winding_override=(1, 0, 1, 0), RM_time_jitter_rad_m2=0.0,
                          sigma_pol_frac=1.5e-4, pa_drift_rate_deg_per_day=0.05,
                          pa_drift_correlation_days=120.0, seed=args.seed)
      print("\n" + "=" * 74)
      print("STAGE 8  observational requirements")
      print("=" * 74)
      sigma_p_values = np.array([3.0e-5, 5.0e-5, 8.0e-5, 1.2e-4, 2.0e-4, 3.5e-4, 6.0e-4])
      n_epoch_values = np.array([2, 4, 6, 10, 16, 24, 36])
      req = requirement_scan(cfg_n3, sigma_p_values, n_epoch_values, n_trial=n_req,
                             use_delay_error=True)
      p_L = sysq.min_pol_fraction_pct()
      print(f"  median significance grid (rows: sigma_p, cols: N_epoch), p_L = {p_L}%")
      print("        " + "".join(f"{int(n):>8d}" for n in n_epoch_values))
      for a, sp in enumerate(sigma_p_values):
          print(f"  {sp:.1e}" + "".join(f"{req['significance'][a, b]:8.1f}"
                                        for b in range(len(n_epoch_values))))
      summary["requirements"] = {
          "sigma_pol_frac": sigma_p_values.tolist(),
          "n_epochs": n_epoch_values.tolist(),
          "significance": req["significance"].tolist(),
      }

    # stage 9 (posterior) moved to run_stats.py, which samples with the per-epoch
    # RM terms that Wilks' theorem requires.
    name = "summary.json" if args.part == "all" else f"summary_{args.part}.json"
    with open(os.path.join(args.outdir, name), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 74)
    print(f"done in {time.time() - t_start:.1f} s; summary written to {args.outdir}/")
    print("=" * 74)


if __name__ == "__main__":
    sys.exit(main())
